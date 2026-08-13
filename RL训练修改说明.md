# Gemma4 GUI 定位 RL 训练 — 关键修改说明（v2：LoRA + SE-GUI reward + bbox 数据）

基于 GUI-G1（GRPO 框架）对 Gemma4 grounding 模型做强化学习。本文件随代码同步更新（每次 push 前修订）。

> **与 v1 的主要差异**：① 改为 LoRA 训练（在合并后的 SFT 模型上新增 adapter）；② reward 改用 SE-GUI 的 point-vs-box 数学；③ 数据补了 bbox（既有中心点也有框）；④ ZeRO-3 → ZeRO-2（LoRA 兼容性）；⑤ 学习率 1e-5、温度 1.2。

---

## 1. 数据（center 点 + bbox）

- **来源**：原始 parquet（`mobile/mobile`）每条标注有 `x_center/y_center/width/height`（像素）。
- **做法**：用 join 脚本把 bbox 补到模型已 SFT 过的 `_text` 数据上——`bbox = [cx-w/2, cy-h/2, cx+w/2, cy+h/2]`，四角各自归一化到 0-1000，新增字段 `target_bbox`。**保留原 system prompt 和 `<answer>` 格式逐字不变**（模型行为不漂）。
- **产物**（`/nfs/wyx/data/mobile_gemma4_v2_text_bbox/`）：`train_10000.jsonl`（1万子集）、`validation.jsonl`（5602），每条**同时有** `target_coordinate`（中心点）和 `target_bbox`（框）。校验 `center-mismatch=0`（bbox 中心 == 中心点）。

## 2. 奖励函数（Reward）

任务输出：`<answer>do(name="Tap", arguments = {"coordinate":[x,y]})</answer>`，坐标 0-1000 归一化整数。**总奖励 = 格式 + 定位**：

| 奖励项 | 系数 | 规则 |
|---|---|---|
| 格式 format | **0.1** | 输出严格符合规定格式（与评测 STRICT_RE 一致）→ 0.1，否则 0 |
| 定位 point | **0.9** | SE-GUI point-vs-box：框内二值(base) + 到框中心二次衰减(decay) |

**point 公式**（移植自 SE-GUI `qwen_module.point_reward`，适配 `<answer>`/0-1000，solution=`target_bbox`）：
`reward = 0.45 × ( base + decay )`，其中
- `base = 1.0` 若预测点落在 GT 框内，否则 0；
- `decay = max(0, 1 − (d/0.05)²)`，d 为预测点到框中心的距离（[0,1] 归一化空间，0.05 = 50px）。

### 关键修复：信号从死到活
SE-GUI 原版 decay 用「角点距离(~1.13)」归一化，对本就准确的模型太平 → 组内 `reward_std≈0.0002`、`loss≈1e-8`，**GRPO 零信号**。改为固定 50px 尺度 + 温度 0.9→1.2 增加生成多样性后，`reward_std 0.0002 → 0.12`（~600×），模型才开始真正学习。

> GRPO 靠「同一 prompt 多个候选之间的奖励差异」学习。差异为 0 就学不动——这是本次最重要的调参。

## 3. 训练参数（LoRA，与 SFT 对齐）

| 参数 | 取值 | 说明 |
|---|---|---|
| base 模型 | `stage1_merged`（开源 grounding SFT 400 步合并模型） | 在合并权重上**新增** LoRA adapter（非续训未合并 adapter） |
| LoRA | r=16, alpha=32, dropout=0.05 | 与 SFT 一致 |
| 学习率 | **1e-5** | LoRA 专用（高于 full-FT） |
| 调度 | cosine + 5% warmup | 与 SFT 一致 |
| 优化器 | AdamW（β2=0.95, weight_decay=0.1） | 与 SFT 一致 |
| DeepSpeed | **ZeRO-2**（`zero2_lora.json`，不含 DS 内置 optimizer） | ZeRO-3 与 LoRA 不兼容 |
| max_prompt_length | 20000（已修复为真正生效） | 原框架硬置 None |
| GRPO 候选数 | 8 | 每个 prompt 采样 8 个候选 |
| batch | 4 卡 × per_device 4 × grad_accum 4 | 每步 8 个 prompt |
| 温度 | **1.2** | 提温增加生成多样性（修信号） |
| 数据 | 1万子集（全集 60.4 万） | 单 epoch |

## 4. 每条轨迹 + 各项 reward 记录

- **文件**：`output/<run>/trajectories_rank{0..3}.jsonl`，每 rank 一份（全量覆盖、无跨 rank 文本聚合）。
- **每条**：训练步、图片、prompt、模型输出、GT(bbox)、**各项奖励**(format/point)、总奖励。
- **TensorBoard**：`reward`、`rewards/format_reward`、`rewards/point_reward`、`reward_std`、`completion_length`。

---

## 踩过的坑（均已解决）
1. **peft 未安装** → `pip install peft`（GUI-G1 env 之前只跑 full-FT）。
2. **ZeRO-3 + LoRA 不兼容**（CheckpointError / `pop from empty deque`）→ 改 **ZeRO-2**。
3. **ZeRO-2 内置 AdamW 要编译 fused_adam 失败** → 去掉 DS optimizer，用 HF 的 `adamw_torch`。
4. **SE-GUI reward 原样信号死** → 锐化 decay(50px) + 提温 1.2。

## 改动文件清单
- `src/open_r1/grpo_rec.py` — format/point 奖励、`messages+target_bbox` 数据加载、registry
- `src/open_r1/trainer/grpo_trainer.py` — 轨迹落盘、`max_prompt_length` 生效
- `data_config/mobile_gemma4_point_bbox_10k.yaml`（+50k/full 备选） — 数据配置
- `run_scripts/run_gemma4_point_rl_lora.sh` — LoRA 启动脚本
- `local_scripts/zero2_lora.json` — ZeRO-2 配置（无 DS optimizer）
- （数据生成脚本在仓库外：`/nfs/wyx/data_pipeline/add_bbox.py`）

> 训练完成后，用 `38_eval_text_http.py`（严格格式 + acc@10/30/50/100）+ `49_eval_text_baseline_bbox.py`（bbox 命中率）对 validation 评测。
