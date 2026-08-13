# Gemma4 GUI 定位 RL 训练 — 关键修改说明

基于 GUI-G1（GRPO 框架）对 Gemma4 grounding 模型做强化学习。相比原框架，主要做了 **3 处修改**：奖励函数、训练参数、轨迹记录。

---

## 1. 奖励函数（Reward）

**任务**：让模型输出正确的点击坐标
`<answer>do(name="Tap", arguments = {"coordinate":[x,y]})</answer>`，坐标为 0–1000 归一化整数。

**总奖励 = 格式奖励 + 定位奖励**：

| 奖励项 | 系数 | 规则 |
|---|---|---|
| 格式奖励 format | **0.1** | 输出完全符合规定格式（与评测脚本要求逐字一致）→ 0.1，否则 0 |
| 定位奖励 point | **0.9** | 预测点离目标越近越高，命中 0.9，偏离过远 0 |

**定位奖励公式**：`0.9 × max(0, 1 − (距离 / 100)²)`，距离 = 预测点与目标点的欧氏距离（0–1000 空间）。

### 关键发现与修复（核心）
- **最初**按惯例把归一化分母设成图像对角线（≈1414）。但 base 模型已经很准（中位误差仅 18 像素），导致绝大多数预测的奖励都挤在 0.89–0.90，**组内奖励方差仅 0.004、loss≈1e-8，几乎学不动**。
- 诊断后把分母改为 **100**（与评测的 acc@100 阈值对齐），奖励立刻拉开：
  - 组内奖励方差：**0.004 → 0.25**（约 60 倍）
  - loss 恢复正常量级，模型开始真正学习

> GRPO 靠"同一 prompt 的多个候选之间的奖励差异"学习。差异为 0 就学不动——这是本次最关键的修复。

---

## 2. 训练参数（与 SFT 对齐）

| 参数 | 取值 | 说明 |
|---|---|---|
| base 模型 | 开源 grounding 数据 SFT 400 步的合并模型 | RL 的起点 |
| 学习率 | 1e-6 | full-FT（SFT 是 LoRA 用 3e-6，全参数微调需更低，避免发散） |
| 学习率调度 | cosine + 5% warmup | 与 SFT 一致 |
| 优化器 | AdamW（β2=0.95，weight_decay=0.1） | 与 SFT 一致 |
| max_prompt_length | 20000 | 原框架把它强制禁用，已修复为真正生效 |
| GRPO 候选数 | 8 | 每个 prompt 采样 8 个候选做组内比较 |
| batch | 6 卡 × 4 × grad_accum 4 | 每个优化步处理 12 个 prompt |
| 训练数据 | 5 万条随机子集（全集 60.4 万） | 单 epoch，约 1 天 |

---

## 3. 每条轨迹 + 各项 reward 记录

为便于排查和监控，**每个生成的候选都落盘**：

- **文件**：`output/gemma4-point-rl-50k/trajectories_rank{0..5}.jsonl`
- **每条记录包含**：训练步、图片路径、prompt、模型输出、目标点、**各项奖励**（format、point）、总奖励
- **TensorBoard 实时曲线**：`reward`（总）、`rewards/format_reward`、`rewards/point_reward`、`reward_std`（组内方差，反映学习信号强弱）

---

## 改动文件清单
- `src/open_r1/grpo_rec.py` — 新增 format/point 奖励函数、新数据格式分支
- `src/open_r1/trainer/grpo_trainer.py` — 轨迹落盘、修复 max_prompt_length 生效
- `data_config/mobile_gemma4_point_50k.yaml` — 50k 子集数据配置
- `run_scripts/run_gemma4_point_rl.sh` — 启动脚本（含上述全部参数）

> 训练完成后，用评测脚本 `38_eval_text_http.py`（严格格式 + acc@10/30/50/100）对 validation 集评测。
