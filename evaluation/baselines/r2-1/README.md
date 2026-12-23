# R2-1 · BIRD Gold 对照

R1-6 未通过固定组奖励审计。R2-1 因此仅训练 Gold，不训练 GRPO。起点是 SFT-42。训练使用 R1-3 冻结的 512 道 BIRD 训练题，覆盖 28 个数据库；BIRD 和 Spider 开发集均保留用于同卡评估。[R1-6 判定](../r1-6/README.md) · [本轮输入与配置冻结](freeze.json)

## 训练

沿用 PT2-3 的 NF4 双重量化、BF16、LoRA rank 8、alpha 16 和相同的七组投影目标。SFT-42 适配器作为初始化权重，优化器重新初始化。每批 4 题、学习率 3e-5、顺序固定、一轮 128 步，共监督 26,246 个 token。全部步骤的梯度有限且非零，训练后保存重载检查与探针生成一致。

RTX 4090 上实际训练 216.48 秒，峰值分配显存 9.08 GiB，峰值预留显存 18.05 GiB。离线 SwanLab 0.10.7 逐步记录已与原始 steps JSONL 一并保存。[原始训练日志](runs/gold-training.log)。完整训练报告、逐步指标和 SwanLab 离线记录保存在本地 `training/runs/bird-gold/`

## 同卡评估

SFT-42 与 Gold 使用同一台 RTX 4090、BF16、32 题批次和 256 token 贪心解码。先生成 token 序列，再在服务器 CPU 上按同一参考和评分器计算执行结果。评测覆盖 BIRD 开发集 512 题、14 库，以及 Spider 开发集 1,032 题、20 库。两个模型组的 1,544 个题目提示保持一致。

| 开发集 | SFT-42 | BIRD Gold | 配对 EX 差，Gold − SFT-42 | 按库配对 bootstrap 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| BIRD | 128/512（25.00%） | 132/512（25.78%） | +0.78 个百分点 | [−2.34, +3.73] |
| Spider | 764/1,032（74.03%） | 763/1,032（73.93%） | −0.10 个百分点 | [−2.39, +2.20] |

BIRD 主结果使用冻结的 Spider 结果比较器。BIRD 自身集合比较器下，EX 为 141/512 对 149/512，Gold 的差值为 +1.56 个百分点，区间 [−1.13, +4.10]。两个结果区间均含零。Spider 结果用于检查遗忘，净变化为 62 道改对、63 道改错。[配对比较及分库明细](comparison.json) · [SFT-42 预测](start_bird_predictions.jsonl) · [BIRD Gold 预测](bird-gold_bird_predictions.jsonl)

BIRD 按冻结 SQL 难度分层，基础层差值 −2.70 个百分点，复杂层 +2.60 个百分点，中间层 +0.31 个百分点。各层区间均含零，作为描述性分层，不支持独立的分层结论。

本地完整复放使用相同 2 秒查询上限，但有 4 条 BIRD 预测的状态因超时与否发生变化，其中 3 条来自 SFT-42，1 条来自 Gold。SFT-42 的 `train_index:02256` 从超时零分变为正确，是唯一改变奖励的复放差异，令配对差从 +0.78 变为 +0.59 个百分点。首次服务器 CPU 评分记录作为正式结果，另存复放敏感性记录供核对。[独立复放](replay/comparison.json)。Spider 两份复放预测与首轮归档逐字节相同，直接使用上一级目录的 `start_spider_predictions.jsonl` 和 `bird-gold_spider_predictions.jsonl`。如需重建完整复放目录，将两份文件复制到 `replay/` 即可。

R2-2 的先决条件未满足，R1-6 固定奖励审计失败。Gold 相对 SFT-42 的 BIRD 点估计提升也低于 R2 后续比较规定的 1 个百分点要求。应记录固定组 GRPO 分支跳过及其证据，不启动短跑或 RL 训练。

## 复现

训练输入、开发提示和参考均由本轮冻结文件校验。以下命令在包含冻结代码、模型、题单和 34 个开发数据库的工作副本运行。现有评分从最后一行复现，不会重复训练或生成。

```sh
.venv/bin/python -m posttrain.r2_gold export evaluation/results/r2-1-inputs
.venv/bin/python -m posttrain.r2_gold train evaluation/results/r2-1-inputs training/runs/sft-42/adapter training/runs/bird-gold
.venv/bin/python -m posttrain.r2_gold infer evaluation/results/r2-1-inputs training/runs/sft-42/adapter start training/runs/bird-gold evaluation/results/r2-1-start
.venv/bin/python -m posttrain.r2_gold infer evaluation/results/r2-1-inputs training/runs/bird-gold/adapter bird-gold training/runs/bird-gold evaluation/results/r2-1-bird-gold
.venv/bin/python -m posttrain.r2_gold score evaluation/results/r2-1-inputs evaluation/results/r2-1-generation training/runs/bird-gold evaluation/baselines/r2-1-replay
```

训练启动前必须已有 SFT-42 适配器。配对评分入口要求生成目录内分别有 `start` 和 `bird-gold` 两个运行子目录，且其运行配置、提示、参考及逐库数据库哈希全部匹配冻结记录。
