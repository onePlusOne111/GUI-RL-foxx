# Gemma4 GUI 定位 RL 训练 — 关键修改说明（v3）

基于 GUI-G1（GRPO 框架）对 Gemma4 grounding 模型做强化学习。本文件随代码同步更新（每次 push 前修订）。

> **v3 新增**：yyp 的 monitor 机制与 top_p、新 reward（point_new / point_new2）、断点续训、**训练中评测**（click_metrics + evaluate 重写）、bs768 系列脚本；以及 lcx 三截图多轮数据的 RL 化数据流水线（rl_tap_data_test）。

---

## 1. 数据

### A. MolmoPoint 单轮点定位（已用于多轮实验）
`/nfs/wyx/data/mobile_gemma4_v2_text_bbox/`：join 原始 parquet 的 w/h 补 `target_bbox`（0-1000），与 SFT 的 system/`<answer>` 格式逐字一致。

### B. lcx 三截图多轮轨迹（新，测试集已构建）
- 底数据 = lcx **训练时**的 `0814/train|val_dataset_v2.before_remove_system_rules_16_18_20260819.jsonl`（逐字复制，即 0818 SFT run 实际读取内容）
- bbox 源 = 标注导出 zip 的 `meta.acceptable_bboxes`（按 `(episode_id, step_id)` join，单框、0-1000、动作点全在框内）
- 产出：`rl_tap_data_test/`（train 4217 条中 235 条 Tap+bbox；val 1011 中 11 条；1637-upload 3 eps 因 lcx 缺图丢弃）
- 流水线：`/nfs/wyx/data_pipeline/build_rl_tap_data.py`（join→过滤→校验→report，可参数化换标注源）
- 训练时 `--image_root /nfs/lcx/foxx/train/dataset`（零图复制）
- **配套代码改造（设计定稿、待实施）**：loader 多轮分支（prompt=去最后 gold 的完整历史）、trainer 多图（≤3 张/样本）、`max_completion_length 80→192`（容纳 `<think>`）

## 2. 奖励函数

总奖励 = format(0.1) + point(0.9)，系数 0.1/0.9 不变。point 家族（均解析 `<answer>do(name="Tap", arguments={"coordinate":[x,y]})</answer>`，solution=target_bbox 0-1000）：

| 名称 | 公式 | 状态 |
|---|---|---|
| point | `0.45×(框内二值 + 固定50px二次衰减)` | 我们的 bs64/bs128 实验用 |
| point_new | SE-GUI 论文原版衰减（角点距离归一） | 信号平缓（参考） |
| **point_new2** | `0.9×(0.6·r_hit + 0.2·r_center + 0.2·r_near)`：r_hit 框内；r_center 框内按框尺寸归一的到中心线性衰减；r_near 框外按 0.15×框对角线指数衰减 | **yyp bs768 系列在用**（框尺寸自适应三段课程）|
| hit / distance | 点击点框内二值 / 到中心原始距离 | **monitor 专用**（只记录不进 advantage）|

关键教训：SE-GUI 原版衰减对本已较准的模型太平（组内 reward_std→0.0002，GRPO 零信号）；锐化衰减+提温后信号恢复 600×。

## 3. 训练配置（yyp bs768 系列，v4 实测有效）

- bs768 = per_device 8 × grad_accum 16 × 6 卡 = **48 prompts/步**；**num_generations 16**；8 epochs；lr 1e-5 cosine；temp 1.0 + **top_p 0.95**（新增字段）
- reward `format point_new2` + monitor `hit distance`
- **训练中评测**：每 30 步在 800 条 test 集上算 `eval_click_acc/format_acc/parsed_ratio`（trainer `evaluate()` 重写 + `click_metrics.py` 共享解析）
- 稳定性：`trap '' HUP`（防 SSH 断连）+ `expandable_segments`（防显存碎片）；断点续训补丁（`_RestoreLrCallback` + adapter 加载）
- **v4 实测**：click_acc 0.689 → 峰值 **0.7375**（step1080/epoch5.2），此后小幅回落；最佳候选 checkpoint-1080-merged

## 4. 记录与监控

- 轨迹：`output/<run>/trajectories_rank*.jsonl`（每条 rollout + 各项 reward + monitors）
- swanlab（verl 式）：`swanlab.login+init(config)` + `SwanlabRawCallback` 裸 key 直传 → **train/ reward/ rollout/ 三组图表**（rollout 含 acc_10/30/50/100、err_mean、completion_length 分布）
- 本地 TensorBoard 同步留档

## 5. 已完成实验与结论（greedy 评测，validation 1000 条）

| 模型 | acc@10 | acc@30 | acc@50 | acc@100 | median(px) |
|---|---|---|---|---|---|
| base SFT | 47.10 | 66.60 | 71.70 | 80.90 | 11.4 |
| bs64×1ep | **49.90** | 67.70 | 72.50 | 80.30 | **10.1** |
| bs128×2ep | 47.70 | **68.80** | **73.90** | **81.50** | 11.2 |

SFT 起点 rollout×RL reward 复现验证：reward 0.604/point 0.504/format 0.100（与训练前 100 步吻合）。训练侧 chat_template 与 SFT/评测 token 级逐位一致（thinking 错位质疑已证伪：两侧均为闭合空思考前缀）。

## 6. 改动文件清单（本次提交）
- `src/open_r1/grpo_rec.py` — swanlab 集成、monitor/eval 参数接线、point_new/point_new2/distance/hit(点击点版)、续训补丁
- `src/open_r1/trainer/grpo_trainer.py` — monitor 机制、top_p、**训练中 evaluate()**、reward 分组指标
- `src/open_r1/trainer/grpo_config.py` — top_p 字段
- `src/open_r1/click_metrics.py` — 共享点击解析/框内判断
- `run_scripts/run_gemma4_point_rl_lora_bs768-yyp*.sh` ×4 — bs768 系列启动脚本
- `data_config/mobile_gemma4_point_bbox_800-test-0817.yaml` — 训练中评测集配置
- 数据/工作区目录（rl_tap_data_test/、scripts/）不入库

## 7. lcx Tap-grounding RL 改造（2026-08-26 push）

任务：对 lcx SFT 后的 Gemma4-12B（starbucks-v2-gui-lora-wrong/checkpoint-264-merged）做 Tap-only grounding RL，数据与 lcx SFT（0814/{train,val}_dataset_wrong.jsonl）逐字对齐，仅叠加 target_bbox 标注。

### grpo_rec.py
- **lcx 多轮数据分支**（`"messages" in example and "action_name" in example` 触发）：掐 gold assistant、历史轮剥 think（对齐 swift `_remove_history_thinking`）、`<image>` 字符串转 image blocks、`solution=target_bbox`、`rate=1.0`；缺标注/缺图样本随机重抽样（旧混合数据的兼容路径；最终版数据已 annotated-only，此路径不再触发）
- **format_reward 修复**：fullmatch → 允许自由推理前缀 + answer 块与 eval STRICT_RE 字节级一致且必须收尾（lcx 输出契约是 `推理.<answer>do(name="Tap"...)`）
- `_attach_target_bbox_from_parquet` 放宽：混合数据部分缺标注时 warning+加载期重抽样（仅全无标注才 fatal）

### trainer/grpo_trainer.py
- **CHAT_TEMPLATE_FILE 环境变量** pin chat_template（=lcx SFT 部署同源 jinja，md5 一致）
- **ROLLOUT_ECHO=1** 逐条打印 rollout（step/rank/episode#step/gt/reward/completion 前 110 字符）
- 多图感知加载 `_load_img_group`（train/eval 两处），processor 传 images 列表
- **eval_format_acc 同步修复**：与 format_reward 同语义（训练中评测在 lcx 推理前缀格式下不再恒 0）

### 新增脚本/配置
- `run_scripts/run_gemma4_rl_tap_lcx0731.sh` — 3 卡(GPU4,5,6) 正式训练：G=8、per_device 8×grad_accum 6（18 prompts/step）、4ep=460 步、lr 1e-5、temp 1.0+top_p 0.95、reward `format point_new2`、monitor `hit distance`、swanlab 实验 rl-tap-lcx0731-3gpu
- `data_config/rl_tap_lcx0731.yaml` / `rl_tap_lcx0731_val.yaml` — 旧版混合数据（有运行时重抽样缺陷，仅留档）
- `data_config/rl_tap_0825.yaml` — **最终版**：annotated-only（train 2804/val 693，零重抽样），配 `--image_root` 合并图根
- `RL_TAP训练诊断_README.md` — 完整诊断：旧数据三重危害（分布漂移/eval 考卷不固定/~34% 伪 GRPO 组）、学得慢定量归因、改进实验矩阵
- `.gitignore` 增补 rl_tap_data_0825/、rl_img_root/；bs768 脚本加 Cursor debug attach 说明（小改）

### 数据流水线（脚本在 /data/wyx/data_pipeline，数据不入库）
- `build_rl_tap_data.py`：lcx SFT 底数据逐字复制 + 三批标注并集（0821b ∪ 0825-17runs ∪ 1637sup）叠加 bbox；3497/3497 全落地、逐字对齐 0 失配；产出 `rl_tap_data_0825/{train,val}_rl_tap_annotated.jsonl`
- 运行结论见仓库外文档：项目交接记忆.md、缺失清单.md
