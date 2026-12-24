# M5-5 · 分层惩罚与动态补采样消融

## 运行配置

仅分层惩罚和仅动态补采样从 M5-2 选定的原 E1 LoRA 独立启动，采用同一冻结的 256 道训练题。按用户确认的评测范围，标准与组合两组沿用历史 E2、E3 的 A5000 成绩。M5-3 的 256 题 checkpoint-0064 保留训练统计。A30 仅用于补跑缺失的两组，种子 43、温度 1.0、每题 4 条候选，每条最多 256 个新 token。每组上限为 262,144 个生成 token 和 9,000 训练循环秒。沿用 R2-2 的只读执行、二值正确性判断和争议组过滤。M5-4 的训练侧 SQLite 对照用于验证偶然匹配，开发集抽查仅用于解释已评分结果。[题单与配置](../../evaluation/baselines/m5-5/plan/) · [训练侧正奖回放](sql-semantic-errors.md#训练侧偶然匹配回放)

| 组别 | 损失所用奖励 | 采样方式 |
| --- | --- | --- |
| 标准 | 1 / 0 | 固定每批 4 题 |
| 仅分层惩罚 | 1 / 0 / −0.1 | 固定每批 4 题 |
| 仅动态补采 | 1 / 0 | 首轮 4 题，按缺口顺序补采，最多两轮 |
| 组合 | 1 / 0 / −0.1 | 首轮 4 题，按缺口顺序补采，最多两轮 |

分层惩罚仅对格式、验证、运行、超时和截断失败给 −0.1。所有组先按二值执行正确性决定是否保留组；分层奖励只改变保留组的优势。补采期间保持当前策略不变，使用同一题池中的后续题。首轮、补采及丢弃候选均计入成本。检查点每 8 个实际批次及末批保存，另支持任意批次结束时提交暂停断点。按最终 256 题、相近总生成 token 和相近实际更新次数比较。后两种口径分别以四组最小终点预算为目标，各取实际保存的最近检查点，等距取预算较低者。

服务器当前设备为 NVIDIA A30 24 GB。A30 用于两组缺失消融。A30 上先前启动的标准组在第 18 批安全暂停，其过程日志保留供核对。A30 组合方案 16 题短跑通过，7 个有效组、3 次更新、2,534 个生成 token，训练循环 203.51 秒，生成和更新峰值保留约 9.53 GiB，适配器重载后固定探针生成一致。短跑日志已同步至本地 `training/runs/m5-5-a30`。两组正式训练和最终检查点评测已完成。

## 暂停、验证与恢复

服务器运行目录为 `/root/text2sql/evaluation/results/m5-5`。暂停请求后，标准或动态补采训练将在本批更新完成后写入完整适配器、AdamW、CPU/CUDA 随机状态、两份日志的提交偏移量和 SHA-256 清单。处于评测时，以一个模型的生成和两次评分为边界。等待 `status` 变为 `paused …` 并确认 GPU 已释放后再关机。

```bash
job=/root/text2sql/evaluation/results/m5-5
touch "$job/pause.request"
cat "$job/status"
```

若在训练中暂停，可从工作区用下面的命令核验最后一个断点。将组名及断点替换为 `status` 和该组最新的 `pause-*.json` 对应值。

```bash
cd "$job/workspace"
/root/text2sql/.venv/bin/python -m posttrain.grpo_ablation_resume \
  "$job/standard/train" "$job/standard/train/checkpoint-0016"
```

持久盘保留时复用整个运行目录。若需搬迁，先核验暂停清单，再复制完整 M5-5 目录，并在目标机准备原 M2-1 数据、原 E1、固定 7B 底座和 M1 开发集输入。保持原工作区代码、题序和 LoRA 设置。换卡模式允许 CUDA、PyTorch 和 bitsandbytes 随 GPU 变化，要求原 TRL、Transformers、PEFT、accelerate 版本及 native BF16。首次在不同环境继续时设置 `M5_ALLOW_MIGRATION=1`，训练会记录卡型、包版本和最后一个源设备批次。Scoring 仍使用冻结 CPU SQL 执行；若生成环境变化，脚本会用新环境完成全部本轮开发集推理。

```bash
cd "$job"
rm -f pause.request
# 同一环境恢复时省略 M5_ALLOW_MIGRATION。
M5_ALLOW_MIGRATION=1 nohup ./run.sh >> launcher.log 2>&1 </dev/null &
```

## 复算

服务器工作区内运行以下命令。配对流程核对各组 256 道训练题、起点、模型身份、四组奖励和优势、原始单次生成、首轮评分及复评分。最终报告须列明设备迁移、训练与评测环境、实际 checkpoint 预算差、逐集主 EX、BIRD 集合 EX、生成与补采成本。

```bash
cd "$job/workspace"
py=/root/text2sql/.venv/bin/python
inputs=/root/text2sql/evaluation/results/m5-3/m1-inputs
work=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' "$py" -m posttrain.grpo_ablation_report select "$job" "$work/selection.json"
cmp "$work/selection.json" "$job/selection.json"
CUDA_VISIBLE_DEVICES='' "$py" -m posttrain.grpo_ablation_report report "$job" "$inputs" "$work/comparison"
cmp "$work/comparison/summary.json" "$job/comparison/summary.json"
```

## 正式结果

四组均从原 E1 出发并处理同一顺序的 256 道训练题。冻结评测使用 Spider 1,032 题和 BIRD Train 内部开发 512 题。训练与评测设备均按表记录。[逐题归档与配对汇总](../../evaluation/baselines/m5-5/final-comparison.json)

| 方案 | GPU | Spider 主 EX | BIRD 主 EX | BIRD 集合 EX | 有效组 / 更新 | 生成 token | 补采题 / token | 训练循环 GPU 小时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史标准 E2 | A5000 | 815 / 1,032 | 212 / 512 | 221 / 512 | 76 / 49 | 45,650 | 0 / 0 | 1.044 |
| 仅分层惩罚 | A30 | 816 / 1,032 | 208 / 512 | 218 / 512 | 64 / 47 | 45,216 | 0 / 0 | 0.896 |
| 仅动态补采 | A30 | 815 / 1,032 | 208 / 512 | 217 / 512 | 72 / 28 | 45,110 | 144 / 24,341 | 0.893 |
| 历史组合 E3 | A5000 | 811 / 1,032 | 206 / 512 | 215 / 512 | 75 / 28 | 45,193 | 140 / 25,009 | 0.907 |

四个终点的生成量最大相差 540 token（相对最小预算约 1.20%），可直接作为相近生成预算的对照。更新数为 28～49，按用户确认的最终检查点评测范围，等更新步数的主 EX 缺少实测。两个 A30 单项方案的训练循环均约 54 分钟。分层惩罚相对历史 E2 的 Spider 改对 7 题、退化 6 题，BIRD 改对 4 题、退化 8 题。动态补采的 Spider 改对和退化均为 5 题，BIRD 改对 2 题、退化 6 题。两个单项方案与 E2 的差值含设备差异。历史同卡组合方案在两个数据集均低于 E2。四组首轮与复评分的主 EX 一致。动态补采组的 BIRD 复评多 1 条可执行记录，组合组少 1 条，集合 EX 一致。
