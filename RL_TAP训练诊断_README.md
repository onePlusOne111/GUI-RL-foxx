# lcx Tap Grounding RL 训练诊断

更新时间：2026-08-25

本文记录 `rl-tap-lcx0731-3gpu` 当前训练为什么看起来“没有效果”，并把当前 run 与上一版开源单图 Point RL（v4）按日志、rollout、reward、配置和 LoRA 更新量做对照。结论优先基于实际日志和轨迹，不把不同数据集上的绝对 reward 直接当成模型能力对比。

## 1. 结论摘要

当前训练**没有完全失效**，但目前还没有出现有统计意义的 eval 增益。

已经确认：

- 训练进程正常，GPU 4/5/6 在工作，没有 OOM、NCCL 崩溃或 dataloader 崩溃。
- rollout 大多数格式正确，`format_reward` 在修复后通常为 0.1；坐标能被解析，point reward 有明显组内方差。
- GRPO 的混合组存在，训练有 advantage 信号；LoRA 权重在变化，不是“没有反向传播”。
- 当前在线训练指标在前 160 步有轻微改善，但 eval click accuracy 仍在约 0.81-0.83 平台，不能称为有效提升。

最重要的限制和风险：

1. **当前 run 只有约 18 个 prompt/update**：3 卡、每卡 batch 8、gradient accumulation 6、group size 8，对比 v4 的约 48 个 prompt/update、group size 16，更新噪声更大。
2. **训练数据存在运行时重抽样**：训练集 2057 条中 690 条没有 `target_bbox`，验证集 511 条中 166 条没有 `target_bbox`。当前 loader 遇到这些条目时随机换样本，而不是使用固定的有效标注子集。这会改变样本分布、产生重复样本，也让每次复现实验不完全相同。
3. **旧 v4 与当前任务不是同一个任务**：v4 是单图、短 completion 的 point/bbox 数据；当前是 lcx 三截图、多轮文本协议、Tap-only 数据。旧 run 的 reward/eval 绝对值不能直接证明当前模型应该达到同样曲线。
4. **当前 eval 不是固定集合**：511 个 nominal index 中有 166 个缺 bbox；每次 `__getitem__` 都会把这些 index 随机替换成有效样本。因此 step 30/60/90/120/150 实际评测的样本构成不同，0.81-0.83 的波动不能严谨证明“没有提升”，也不能证明“已经提升”。
5. **point_new2 只评价最后一个坐标相对 bbox 的位置**。如果模型根据错误的界面状态选择了错误按钮，但恰好生成了某个坐标，reward 只会按坐标判定；反过来，如果整段多轮行为决策错误，最后一步坐标 reward 不能修正前面的决策。
6. **point_new2 的实际理论上限是 0.72，不是注释语义暗示的 0.9**：hit 与 near 互斥；命中时最高只能得到 `0.9×(0.6+0.2)=0.72`。这会把全命中组的框内精度信号压缩在 0.54-0.72 之间。
7. **当前 run 尚未完成**：正式配置计划 460 optimizer steps，最近检查到 step 163 左右（约 35%）。现在可以判断“尚未检测到明确 eval 增益”，不能据此断言跑完后一定没有收益。

## 2. 运行配置对照

| 项目 | 上一版开源 Point RL v4 | 当前 lcx Tap RL |
|---|---:|---:|
| 模型 | `stage1_merged` | `checkpoint-264-merged` |
| 数据 | 单图 10k bbox/point | 三截图、多轮文本、Tap bbox |
| GPU | 6 | 3（4/5/6） |
| `num_generations` | 16 | 8 |
| 每卡 train batch | 8 | 8 |
| gradient accumulation | 16 | 6 |
| 每次 update 的 prompt 数 | 48 | 18 |
| 每次 update 的 rollout 数 | 768 | 144 |
| learning rate | 1e-5 | 1e-5 |
| LoRA | r=16, alpha=32 | r=16, alpha=32 |
| reward | `format + point_new2` | `format + point_new2` |
| temperature | 1.0 | 1.0，`top_p=0.95` |
| max completion | 80 左右 | 192 |
| epoch | 8 | 4 |
| 日志总 optimizer steps | 1664 | 计划 460 |

证据文件：

- 当前脚本：`src/open-r1-multimodal/run_scripts/run_gemma4_rl_tap_lcx0731.sh`
- 当前日志：`src/open-r1-multimodal/train_rl_tap_lcx0731.log`
- 旧日志：`logs/gemma4-point-rl-lora-10k-bs768-rewardNew2_0818-v4.log`
- 旧 swanlab 配置：`src/open-r1-multimodal/swanlog/run-20260818_002456-d2c2wgx8/files/config.yaml`

## 3. 当前训练日志证据

当前日志在 step 30、60、90、120、150 的 eval 结果为：

| step | click_acc | hit | parsed | format |
|---:|---:|---:|---:|---:|
| 30 | 0.8297 | 424/511 | 494 | 494 |
| 60 | 0.8102 | 414/511 | 497 | 497 |
| 90 | 0.8297 | 424/511 | 492 | 492 |
| 120 | 0.8297 | 424/511 | 493 | 493 |
| 150 | 0.8278 | 423/511 | 494 | 494 |

这不是上升曲线，而是约 0.81-0.83 的平台和采样波动。尤其 step 30、90、120 的命中数完全相同，说明 greedy eval 的主要决策没有发生可见改变。

训练侧的全程/分段聚合（截至约 step 160）：

| 指标 | 前 30 步 | 最近 30 步 | 变化 |
|---|---:|---:|---:|
| reward | 0.6175 | 0.6446 | +0.0271 |
| point_new2 | 0.5226 | 0.5482 | +0.0256 |
| hit | 0.7685 | 0.8044 | +0.0359 |
| distance | 100.55 | 93.37 | -7.18 |
| loss | 0.01138 | 0.01020 | 小幅下降 |
| grad_norm | 1.155 | 0.501 | 下降但非零 |

这说明在线 sampled rollout 有轻微改善，不能说梯度完全没有作用；但这种改善还没有转化为固定 eval 的稳定提升。

当前日志中也出现明显的 batch-to-batch 波动。例如：

```text
step 158: point=0.6200, hit=0.9167, distance=84.01
step 159: point=0.5003, hit=0.7222, distance=76.19
step 160: point=0.5432, hit=0.7986, distance=117.8
step 161: point=0.5228, hit=0.7778, distance=128.8
step 162: point=0.5444, hit=0.7847, distance=94.24
step 163: point=0.5617, hit=0.8264, distance=111.9
```

这更像是小 prompt batch 带来的高方差，而不是训练已经稳定收敛。

## 4. Rollout 格式和值检查

### 4.1 正确且高 reward 的 rollout

```text
gt=[400, 913, 600, 989]
The Starbucks app is now open. I'll navigate to the menu ...
<answer>do(name="Tap", arguments = {"coordinate":[500,951]})</answer>
format=0.100, point_new2=0.715, hit=1, distance=2.236, total=0.815
```

该样本的坐标落在 bbox 内且接近中心，reward 计算正常。

### 4.2 格式正确但点击错误的 rollout

```text
gt=[874, 34, 999, 89]
... I'll tap the "Menu" tab at the bottom ...
<answer>do(name="Tap", arguments = {"coordinate":[500,938]})</answer>
format=0.100, point_new2≈0, hit=0
```

格式奖励仍然给 0.1，但坐标远离目标框，point reward 接近 0。这是预期行为，说明 reward 能区分格式和位置。

### 4.3 训练中出现的格式异常

step 163 的部分 rollout 类似：

```text
I tapped "Order" but it opened a "Choose a store" page ...
```

没有最终 `<answer>` 块时，format 和 point 都会为 0。当前这类异常不是主流，但会增加组内噪声。日志统计显示 format 成功率大多数 batch 在 0.92-1.00 之间，而不是全为 0。

### 4.4 Rollout 分布

在当前已落盘的约 1.88 万条 rollout 上：

| point_new2 区间 | 占比 | 解释 |
|---|---:|---|
| `<0.01` | 11.7% | 全错、未解析或远离 bbox |
| `0.01-0.55` | 12.7% | 未命中但距离较近，或命中边界附近 |
| `0.55-0.62` | 12.8% | 命中但离中心较远 |
| `0.62-0.68` | 24.4% | 命中且较准 |
| `0.68-0.72` | 38.4% | 接近 point_new2 上限 |

约 76% 的 rollout 命中 bbox，约 38% 接近高分。因此 `point=0.52` 不是“所有 rollout 都错”，而是“多数已对、剩下错误又分成行为错和定位偏差两类”。

按完整 group 统计：

- 全命中组：51.6%
- 有对有错的混合组：41.9%
- 全未命中组：6.5%

混合组比例是正常的，确实可以提供 GRPO 学习信号。全命中组只提供框内精度信号；全未命中组中心化后信号很弱。

## 4.5 旧 v4 的真实生成格式

旧 v4 的 token dump 中 completion 是纯 answer，例如：

```text
<answer>do(name="Tap", arguments = {"coordinate":[532,818]})</answer><turn|>
```

旧 run 的 completion 平均约 25.86 tokens；当前 lcx rollout 是“自然语言推理前缀 + answer”，平均约 64 tokens。两者虽然 reward 函数名相同，但 token 数、格式路径和停止位置不同，loss 的绝对值不能直接横向比较。


当前 point reward 实现为：

```text
point_new2 = 0.9 * (0.6 * hit + 0.2 * center + 0.2 * near)
总 reward = format(0.1) + point_new2
```

`point_new2` 使用 bbox `[x_min, y_min, x_max, y_max]`，预测坐标在 0-1000 空间，解析使用 `"coordinate":[X,Y]`。代码位置：

- reward：`src/open-r1-multimodal/src/open_r1/grpo_rec.py:885`
- advantage/loss：`src/open-r1-multimodal/src/open_r1/trainer/grpo_trainer.py:935-1099`

当前 GRPO advantage 是组内中心化，但**不除以组内标准差**：

```python
advantages = rewards - mean_grouped_rewards
```

这和旧 GUI-G1/v4 语义一致，因此不是当前独有的 bug。当前混合组仍会产生较大的正负 advantage；全命中组中只有细小的框内差异可用。

当前 loss 还按 completion token mask 求和再除以固定 64：

```python
loss = ((per_token_loss * completion_mask).sum(dim=1) * rates / 64).mean()
```

当前 completion 平均约 64 tokens，旧 run 约 26 tokens，所以 loss 和 grad 的绝对值不能直接比较。当前 `clip_ratio=0`，没有看到 PPO clipping 把更新全部截掉。

LoRA checkpoint-52 到 checkpoint-104 的检查结果：

```text
真正 lora_A/lora_B 张量相对变化约 0.0141%
```

因此参数确实在更新，但更新幅度很小，不能把“eval 没变”解释成 LoRA 完全没有训练。

## 6. 为什么当前看起来没有效果

### 已排除

- 权重无法读取：已通过组权限修复。
- 模型加载失败：smoke 和正式 run 都成功加载。
- rollout 全部格式错误：已修复 `format_reward`，当前格式成功率通常 >0.92。
- reward 全部为零：point_new2 和 hit/distance monitor 都有非零值。
- 反向传播完全失效：LoRA checkpoint 有变化，grad_norm 非零。
- NCCL 或 OOM：当前进程正常运行，GPU 显存稳定。

### 主因一：更新规模和有效 batch 明显小于 v4

v4 每次 update 使用约 48 个 prompt、768 条 rollout；当前只有 18 个 prompt、144 条 rollout，分别约为 v4 的 37.5% 和 18.75%。当前每一步的 reward 统计自然更抖，固定 eval 也更难看到稳定变化。

### 主因二：当前起点已经较高，错误不是单纯的坐标偏移

当前 rollout 约 76% 已命中 bbox，很多样本 point 已接近上限。剩余错误中有一部分是模型对界面状态或任务步骤判断错误，单个最终 Tap bbox reward 不能有效告诉模型“前面的哪一步决策错了”。这和 v4 初期大量明显 miss 的学习问题不同。

### 主因三：运行时随机重抽样破坏了数据可复现性

训练数据构造时保留了 2057 条，其中 690 条没有 bbox；验证集保留 511 条，其中 166 条没有 bbox。loader 的行为是随机选择另一条满足条件的样本：

```python
new_index = random.randint(0, len(self.list_data_dict) - 1)
example = self.list_data_dict[new_index]
```

这会导致：

- 一个 nominal batch 里的真实样本不是固定 dataset index；
- 缺标注样本被反复替换，部分有效样本被过采样；
- 不同 rank 的随机采样使每次训练轨迹不同；
- eval 的样本数仍显示 511，但有效带 bbox 样本只有 345 条，统计解释不直观。

这不是“梯度为零”的直接原因，但会降低信噪比，必须在下一轮前处理。

### 主因四：旧 run 的“有效果”不能直接作为当前 run 的预期

旧 v4 的 point 平滑趋势约从 0.30 上升到 0.44，hit 从约 0.55 上升到约 0.64；它开始时有大量低分样本。当前从约 0.52 起步，约 76% 已 hit，剩下的提升属于困难长尾。旧模型、图像数、对话协议、completion 长度、数据规模也都不同。

## 7. 后续改进建议

按优先级执行，每次只改变一个变量。

### P0：固定有效数据集，取消运行时重抽样

从 `train_rl_tap.jsonl` 和 `val_rl_tap.jsonl` 预先过滤：

- `target_bbox` 存在且长度为 4；
- 所有 `images` 存在；
- image placeholder 数量等于 images 数量；
- `messages`、`action_name`、episode/step 字段完整。

生成固定文件，例如：

```text
train_rl_tap_annotated.jsonl
val_rl_tap_annotated.jsonl
```

训练时如果遇到坏样本直接报错，而不是随机换样本。固定有效样本后，才能比较 checkpoint-0、checkpoint-52、checkpoint-104 的真实变化。

### P1：建立固定 checkpoint-0 eval 基线

使用 RL 启动前的 `checkpoint-264-merged`，在与训练完全相同的 345 条有效 val 样本上保存：

- click_acc
- parsed_ratio
- format_acc
- point_new2 mean/std
- hit rate
- center distance
- 按 episode/task batch 的错误率

之后每个 checkpoint 使用同一顺序、同一采样策略、同一 greedy generation 配置评测。当前 511 条中混有 166 条缺 bbox，不能继续作为唯一主指标。

### P2：先增大每次 update 的 prompt 数，不改 reward

三卡条件下优先尝试：

- 保持 `num_generations=8`；
- `per_device_train_batch_size=8`；
- `gradient_accumulation_steps=12`，有效 prompt/update 从 18 增至 36；
- 或使用更多 gradient accumulation，观察墙钟时间和显存。

这会降低 batch 方差，但不会改变 reward 语义。

### P3：单独 A/B `num_generations=16`

固定总 prompt batch 后比较 `G=8` 与 `G=16`。G=16 更容易把“全对组”变为有对有错的混合组，但每次 rollout 计算量和显存压力会增加。只做一项变量改变，记录：

- 混合组比例
- reward_std
- point/hit/distance
- eval click_acc
- LoRA delta

### P4：延长 optimizer steps，而不是只看 4 epoch

当前 460 步尚不足以与 v4 的 1664 步相比。先完成固定数据和 baseline，再选择 800 或 1200 steps。不能仅根据在线 reward 判断，应以固定 eval 的置信区间和 checkpoint 对照判断。

### P5：最后再实验 advantage 标准化

当前实现与旧 v4 保持一致：

```python
advantages = rewards - mean_grouped_rewards
```

可以单独做实验：

```python
advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
```

但这会改变优化尺度，不能和 P2/P3 同时改。若开启，必须同时记录 reward_std、grad_norm、clip_ratio 和 eval，防止少数异常组放大梯度。

### P6：补充行为级 reward 或数据

如果错误主要是“模型看错页面状态、选择了错误动作”，单个最后 Tap bbox reward 不足。可考虑：

- 对 assistant 的 action_name 与标注动作做显式一致性奖励；
- 对完整多轮轨迹按 step 评价，而不是只评价最后一个 Tap；
- 增加错误决策和相似按钮的 hard-negative 样本；
- 保留 point reward 作为定位 dense reward，另加行为合法性/动作名 reward。

这属于 reward 设计变化，应在 P0-P5 验证完成后做，避免同时改变太多变量。

## 8. 推荐实验矩阵

| 实验 | 固定项 | 唯一变量 | 主要判断 |
|---|---|---|---|
| A | 固定有效 train/val，G=8 | 当前配置 | 得到可信 checkpoint-0→N 基线 |
| B | A 的全部设置 | prompt/update 增大 | 验证是否为 batch 噪声 |
| C | A 的全部设置 | G=16 | 验证混合组比例和相对学习信号 |
| D | A 的全部设置 | 训练步数 800/1200 | 验证是否只是训练不足 |
| E | A 的全部设置 | advantage 标准化 | 验证细粒度框内信号是否被放大 |
| F | A 的全部设置 | 行为/动作 reward | 验证剩余错误是否是决策而非定位 |

每个实验至少保存：训练日志、每 rank rollout、固定 eval JSON、每个 checkpoint 的 LoRA delta 和 swanlab run id。

## 9. 复核命令

查看当前训练进度：

```bash
cd /nfs/wyx/GUI-G1-main/src/open-r1-multimodal
grep -E "\| [0-9]+/460|\[eval step=" train_rl_tap_lcx0731.log | tail -20
```

查看 rollout：

```bash
python - <<'PY'
import json
p = 'output/rl-tap-lcx0731-3gpu/trajectories_rank0.jsonl'
for i, line in enumerate(open(p)):
    if i == 10: break
    x = json.loads(line)
    print(x['step'], x['gt'], x['rewards'], x['completion'])
PY
```

查看 checkpoint 训练步数：

```bash
python - <<'PY'
import json
p = 'output/rl-tap-lcx0731-3gpu/checkpoint-104/trainer_state.json'
x = json.load(open(p))
print(x['global_step'], x['epoch'])
PY
```

## 10. 最终判断

当前训练的准确表述不是“训练代码完全没有效果”，也不是“已经证明 RL 有效”：

> **训练管线正常，在线 sampled reward 有轻微正向变化，LoRA 在更新；但固定 eval 在前 150 步没有稳定提升。由于当前有效 batch 较小、数据运行时重抽样、任务协议与旧 v4 不同、起点已经较高且剩余错误包含行为决策错误，目前不能把结果归因于 reward 或模型能力的稳定提升。下一轮必须先固定有效标注数据和 checkpoint-0 eval，再用单变量实验区分 batch 噪声、训练步数不足和 reward 覆盖不足。**
