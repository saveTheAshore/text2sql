# M5-3 · 完整题池标准 GRPO

M5-2 的两集主 EX 对照选定原始 E1 作为起点，正式训练从该适配器独立启动。[选型记录](../../evaluation/baselines/m5-2/selection.json) · [原 M5-1 冻结题单与预算](m5-plan.md)

最终模型的 Spider 主 EX 为 **79.17%**，BIRD Train 内部开发主 EX 为 **42.77%**，相对原 E1 的 RTX 4090 评测分别提高 0.78 和 1.76 个百分点。完整训练覆盖 1,507 道题，经历三段跨设备断点恢复，共 268 次有效更新。实际执行仅评测最终模型，详情见[最终结果](#正式训练完成与最终模型评测)。

## 执行计划与 CPU 验证

M5-3 复用 M5-1 计划中全部 1,507 道合格训练题及原始顺序，前 256 题与历史正式 E2 一致，后 1,251 题按来源及难度分层追加。保持 E2 的二值奖励、整组争议筛除、固定每批四题、每题四候选、温度 1.0、Transformers 采样、反传微批量 2 和原 optimizer 配置。最后一批为 3 道题。训练期间奖励全同、争议或参考不可用的组按原规则跳过，计入已处理题数。

| 产物 | 摘要或状态 |
| --- | --- |
| [正式计划](../../evaluation/baselines/m5-3/plan.json) | `d49445aed20daaaf82c84c35de8fc876e6b9a5182aa66aed3e5ab35d23a204c4` |
| [成员顺序](../../evaluation/baselines/m5-3/members.jsonl) | `659a55c008234f5d688b490eea3eb65448aa299d51bf30a0dc65802f81d73ba1` |
| [16 题短跑计划](../../evaluation/baselines/m5-3/pilot/plan.json) | `6ad42c2c0888f8b2df9b7cf32cffeb2a2d5e06312dc0060afac92fff40ffc915` |
| [16 题短跑顺序](../../evaluation/baselines/m5-3/pilot/members.jsonl) | `7dc7adff350f4a30b27f1707ad8a37807d8f9f8b6564e1a9dca3a8e3ef6abab6` |
| [正式参考回放](../../evaluation/baselines/m5-3/cpu-preflight.json) | 1,507/1,507，无异常 |
| [短跑参考回放](../../evaluation/baselines/m5-3/pilot/cpu-preflight.json) | 16/16，无异常 |
| [R2-2 回归](../../evaluation/baselines/m5-3/r2-2.json) | 反例和正确对照通过 |

验证了 E1 适配器及配置、M2-1 数据文件及清单、72 个训练快照、完整成员和 M5-2 选型摘要。正式题单与 M5-1 原始成员文件逐字节一致。重新构造执行与短跑计划时，正式计划、正式成员、短跑成员复算结果一致；短跑计划额外固定每两批保存断点。

现有训练器新增对 M5-3 派生计划的验证、最后三题批次及断点恢复支持。如时间上限在一批执行中达到，保存完整批次的已提交断点后停止开始下一批。CPU 回归验证在第 376、377 批分别可恢复 1,504、1,507 条日志，拒绝末批错误题量和错序日志；83 项单元测试通过。历史 E2 的 49 次有效更新及 45,650 个生成 token 用更新后的日志核验入口复算一致。

## 初始运行计划与预算

初始方案安排六次阶段评测。实际按后续决定只评测最终模型，保存阶段训练状态。

1. GPU 短跑从 E1 开始，取正式题单前 12 题再加入余下题池中提示最长的 4 题。第 2 批（处理 8 题）保存适配器、优化器和 RNG 后主动暂停，恢复同一断点并完成剩余 8 题。检查完整 16 组日志、有效更新、重载和实际吞吐，按 377 批外推正式训练耗时。正式训练另从 E1 初始化。
2. 完整题池 1,507 题、377 批、候选上限 6,028 条，生成 token 上限 1,543,168。累计训练循环限 10 小时。每 8 批及最后一批保存可恢复断点。
3. 训练后核验六个评测检查点的权重哈希、完整 optimizer/RNG 状态、日志提交位置和实际更新，按 M1 分别生成两集预测并评分两次。另用同卡、同包版本重评原 E1，比较每个检查点相对 E1 和本轮 256 题检查点的题目级得失。

| 累计题数 | 批次 |
| ---: | ---: |
| 256 | 64 |
| 512 | 128 |
| 768 | 192 |
| 1,024 | 256 |
| 1,280 | 320 |
| 1,507 | 377 |

同 A5000 历史 E2 按题数外推训练约 6.15 小时，六次评测模型加载及生成约 1.09 小时，另外预留同卡 E1 复核、短跑、CPU 评分及开销。可租 A5000 24 GB，建议预留 12 小时。如果使用 RTX 4090 24 GB，建议先预留约 8 小时，实际训练时长通过短跑吞吐复核。历史 E2 在 A5000 单卡峰值保留显存 11.97 GiB，M1 BF16 合并评测峰值 17.59 GiB。M5-3 使用相同最大输入范围；服务器需另有约 20 GiB 可用磁盘供检查点和日志存放。

## 复现命令

从仓库根目录执行 CPU 构建，要求冻结备份数据、E1 权重与本地 SQLite 快照可用。

```sh
backup=training/runs/server-backup.CsRsub
rebuild="$(mktemp -d /tmp/m5-3-plans.XXXXXX)"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m posttrain.m5_grpo_plan \
  --data "$backup/data/processed/m2-1" \
  --adapter "$backup/evaluation/results/m2-3/train/adapter" \
  --out "$rebuild/plan"
for file in plan.json members.jsonl pilot/plan.json pilot/members.jsonl; do
  cmp "$rebuild/plan/$file" "evaluation/baselines/m5-3/$file"
done

preflight="$(mktemp -d /tmp/m5-3-preflight.XXXXXX)"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m posttrain.m3_grpo \
  --data "$backup/data/processed/m2-1" --e1 "$backup/evaluation/results/m2-3/train" \
  --out "$preflight/full" --plan evaluation/baselines/m5-3 --seed 43 \
  --temperature 1.0 --preflight-only
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s tests
```

服务器沿用原 `/root/text2sql` 数据、权重和 Python 环境，创建独立的 `evaluation/results/m5-3/workspace`，同步训练、验证代码及冻结计划，指向原始数据库和模型文件，解包 M4 保存的 M1 冻结输入。先执行 [短跑脚本](../../evaluation/baselines/m5-3/pilot.sh)，通过后执行 [正式训练、评测与复算脚本](../../evaluation/baselines/m5-3/run.sh)。后续保存正式配置、SwanLab、原始采样及优势、最终和阶段检查点摘要、逐题预测、复算与训练规模曲线（比较入口为 [m5_grpo_report.py](../../posttrain/m5_grpo_report.py)）。

## RTX 4090 短跑及正式运行启动

服务器具备 RTX 4090 24 GB、CUDA 12.6 对应 PyTorch 2.7.1、Transformers 4.53.3、TRL 0.20.0、PEFT 0.16.0、bitsandbytes 0.46.1 与 SwanLab 0.10.7。E1 适配器及配置、GRPO 冻结题单、M1 权重元数据和 1,544 题评测快照均经核验。

16 道训练侧题目的四批短跑完成。前两批在第 8 题保存第 2 批断点并退出，后两批恢复断点继续，最终适配器重载结果一致。4 批含最长的 4 道提示，全程 Transformers 生成 64 条候选、3,398 token，3 个有效组，2 次有效更新，采样阶段峰值保留显存 12.00 GiB，更新峰值保留显存 9.53 GiB。

训练循环累计 180.35 秒，生成吞吐 20.47 token/秒，保守按 377 批外推约 4.72 小时。短跑最后一批集中最长提示且全部为全错组，因此该外推包含较重的批次。前 12 道题的三批耗时约 84 秒，代表性耗时低于保守估计。沿用 10 小时训练循环上限，RTX 4090 上预期正式训练及七轮模型评测在约 6 小时内完成；按实际日志更新估算。

[短跑报告](../../evaluation/baselines/m5-3/pilot/report.json) · [短跑预算](../../evaluation/baselines/m5-3/pilot-summary.json) · [断点恢复日志](../../evaluation/baselines/m5-3/pilot.log)

本地 CPU 按短跑原始组和步日志独立复算，短跑汇总与服务器逐字节一致。正式训练于服务器时间 2026-12-22 21:18:40 从原 E1 启动，服务器目录为 `/root/text2sql/evaluation/results/m5-3`。

## 用户确认暂停与 5090 续训

用户在正式训练期间要求暂停并在后续更换 RTX 5090。RTX 4090 训练进程于服务器时间 2026-12-22 22:03:42 在第 80 批检查点原子提交后主动停止，退出码 143 为此次主动暂停产生。GPU 已释放。

| 已提交指标 | 第 64 批评测点 | 第 80 批暂停点 |
| --- | ---: | ---: |
| 累计题数 | 256 | 320 |
| 有效更新 | 46 | 58 |
| 生成 token | 44,955 | 58,163 |
| 累计训练循环（分钟） | 33.44 | 43.22 |

第 80 批已完整保存 LoRA 权重、AdamW 状态、CPU/CUDA RNG、原配置摘要及逐题和逐步日志提交位置。后续从第 81 批恢复，剩余 297 批、1,187 题。第 64 批检查点也已同步，供后续统一在 5090 上评测。两个断点与对应原始日志共约 466 MiB，均已备份本地 `training/runs/m5-3-paused-0080`，逐文件 SHA-256、断点配置、日志前缀和 optimizer/RNG 状态均通过复验。[暂停清单和哈希](../../evaluation/baselines/m5-3/pause.json)

跨设备继续训练需要使用支持 Blackwell 的 CUDA/PyTorch 环境，并保留当前冻结的 TRL、Transformers、PEFT 和 accelerate 版本。新 GPU 上先运行独立的 [5090 短跑脚本](../../evaluation/baselines/m5-3/pilot-5090.sh)，验证相关依赖、最长提示采样、反向传播和真实断点恢复。通过后同步更新的训练代码，在正式目录执行 [5090 续训脚本](../../evaluation/baselines/m5-3/resume-5090.sh)，以 `--resume checkpoint-0080 --allow-device-migration` 继续；旧配置文件及原断点摘要保持原样。迁移逻辑只允许已核验的暂停点从 4090 更换至 5090，保留冻结训练设置，并记录两个 GPU、驱动与包环境、迁移时的题量和实际更新数。完全恢复 optimizer、CPU/CUDA RNG 与日志后才开启下一批；不同 GPU 的数值与采样轨迹可能变化，最终报告须分别列出 4090 和 5090 的训练成本，七轮模型评测统一使用 5090。设备迁移和第 80 批实际暂停文件已通过 CPU 校验，86 项单元测试通过；GPU 跨卡恢复仍待在新服务器实际验证。

当前正式 M5-3 尚未完成。等待用户提供 RTX 5090 服务器后接续，无须重复第 1～80 批。


## 改用 RTX 3090 续训

用户在暂停后确认没有 RTX 5090 可用，选择 RTX 3090 24 GB。新服务器仍保留原正式运行目录，复核第 80 批 checkpoint state、adapter、config 与 members/groups/steps 日志摘要均与本地暂停备份一致。RTX 3090 支持当前 PyTorch 2.7.1+cu126 的 BF16，TRL、Transformers、PEFT、accelerate、bitsandbytes 与 SwanLab 版本均与原 4090 运行一致。

已将迁移入口扩展至 RTX 3090，CPU 用真实暂停文件模拟目标设备配置并验证原始 config 不变，87 项单元测试通过。于服务器时间 2026-12-22 22:27:16 启动独立的 [3090 短跑脚本](../../evaluation/baselines/m5-3/pilot-3090.sh)。3090 短跑通过，16 个训练题和 64 条生成候选完整记录，产生 4 个有效组、2 次有效更新，断点恢复与最终适配器重载均通过。本卡采样吞吐 15.44 token/秒，峰值保留 12.00 GiB，4 批训练循环累计 225.15 秒；本地复算 [短跑汇总](../../evaluation/baselines/m5-3/pilot-3090-summary.json) 与服务器逐字节一致。按短跑含最长提示的保守时长外推，剩余 297 批约 4.64 小时，结合 4090 已跑 80 批和两卡短跑吞吐差异，估算约 3.5～4.7 小时训练，评测另约 1 小时。于服务器时间 2026-12-22 22:39:10 执行 [3090 续训脚本](../../evaluation/baselines/m5-3/resume-3090.sh)，从第 81 批继续，所有六个检查点与 E1 统一在本轮 3090 上评测。两种训练硬件的实际训练成本独立记录。

3090 正式迁移已验证：原 config 与 checkpoint-0080 摘要保持一致，迁移记录由训练入口实际生成，第 81 批正常产生下一次有效参数更新（累计 59 次）。[实际设备迁移记录](../../evaluation/baselines/m5-3/device-migration.json)。

## 第 160 批停止训练

用户要求结束本次训练、保存断点并关闭服务器。服务器于 2026-12-22 23:47:40 在第 160 批完整检查点提交后主动停止，退出码 143，GPU 已释放。

| 已提交训练指标 | 第 128 批 | 第 160 批 |
| --- | ---: | ---: |
| 累计题数 | 512 | 640 |
| 有效训练组 | 143 | 178 |
| 有效参数更新 | 96 | 120 |
| 生成 token | 97,914 | 123,246 |
| 累计训练循环（分钟） | 82.77 | 107.94 |

RTX 4090 完成前 80 批，训练循环耗时 2,593.24 秒（43.22 分钟）；RTX 3090 恢复并完成另 80 批，训练循环耗时 3,883.46 秒（64.72 分钟）。累计处理 640 道题，剩余 867 道题、217 批。本次用户主动停止时尚未完成全量训练和开发集阶段评测，当前训练日志仅反映采样奖励、有效组与更新过程，尚无完整的 M5-3 主 EX 成绩。第 64、128 批的阶段检查点及第 160 批最新完整 optimizer/RNG 断点均保留，可在后续决定是否继续。

本地已经完整备份第 128、160 批新断点和原始日志，并从之前已验真备份中补入第 64 批评测断点，统一保存于 `training/runs/m5-3-paused-0160`（约 702 MiB）。已独立加载两个新 checkpoint，验证模型权重、AdamW 状态、CPU/CUDA RNG、配置摘要及提交日志位置；第 160 批状态文件 SHA-256 为 `55d1410f4f725edca33107b92a85efb3aa04cf45a1715aa106ba3f0fafc4bb08`。640 组日志逐组重新计算二值奖励和组内优势，246 组全对、150 组全错、60 组争议过滤、6 组参考不可用、178 组有效。有效更新 120 次，2,536 条候选，错误候选得到正优势的数量为 0。评测尚未进行。

[最后停止点清单](../../evaluation/baselines/m5-3/pause-0160.json) · [独立复算的部分训练统计](../../evaluation/baselines/m5-3/partial-training-summary.json)

用户若后续决定继续，使用第 160 批完整断点从第 161 批接续。当前 M5-3 保持未完成状态，服务器可以关机。

## 2026-12-23 恢复至 RTX 4090

用户安排 RTX 4090 继续。服务器实际可用显存约 22.5 GiB，冻结第 160 批断点及日志完整。CUDA 12.6、PyTorch、训练包版本与前两段一致；扩展迁移入口验证多次迁移链，保持原 config.json 和第 80 批迁移记录不变，新增 [第 160 批设备迁移](../../evaluation/baselines/m5-3/device-migration-0160.json)。88 项 CPU 测试通过。服务器时间 08:56:42 从第 160 批恢复，第 161 批实际有效更新通过（累计 121 次）。本轮统一在 4090 上完成 E1 和六个检查点评测，分别核算三段硬件训练成本。

### 最终模型单独评测

用户在本轮续训期间确认仅评测当前最终模型，复用已有评测；保留六个训练检查点及对应组、步数、token、耗时，不再为前五个阶段生成开发集预测。原 E1 直接复用 M5-2 的 4090 评测归档，两份评分已一致并且冻结题单、适配器、解码、软件版本及 GPU 型号核验一致；显存容量不同。历史 E2/E3 成绩继续按原评测硬件标注。训练运行结束先独立核验检查点目录，原多轮评测流程按用户要求退出后，由 [最终模型评测脚本](../../evaluation/baselines/m5-3/evaluate-final-only.sh) 接续一次冻结生成、两次评分及配对复算。未评测阶段不报告 EX 曲线或最佳阶段。

## 正式训练完成与最终模型评测

2026-12-23 11:17:45 正式训练及检查点目录核验结束。全部 1,507 道训练题、377 批（末批 3 题）按冻结顺序执行，最终适配器重载一致。用户确认只评测最终模型，复用 M5-2 的 E1 4090 评测；最终生成、评分和比较于 11:27:25 结束，退出码为 0。原多轮评测流水线按明确调整退出码 75，不属于训练错误。

### 主 EX 与同口径历史对照

| 数据集 / 指标 | E1（复用） | M5-3 最终模型 | 变化 |
|---|---:|---:|---:|
| Spider 主 EX | 809/1,032（78.39%） | 817/1,032（79.17%） | +0.78 pp |
| BIRD Train 内部开发主 EX | 210/512（41.02%） | 219/512（42.77%） | +1.76 pp |
| BIRD 集合 EX | 220/512（42.97%） | 229/512（44.73%） | +1.76 pp |
| Spider 可执行率 | 1,000/1,032（96.90%） | 1,001/1,032（97.00%） | +0.10 pp |
| BIRD 可执行率 | 481/512（93.95%） | 478/512（93.36%） | −0.59 pp |

Spider 改对 19 题、退化 11 题；BIRD 改对 13 题、退化 4 题。Spider 结果不同减少 7 题、生成截断减少 1 题；BIRD 结果不同减少 10 题、执行截断减少 2 题、生成截断减少 1 题，校验失败增加 4 题。执行口径和分母均沿用 M1。历史标准 E2 的主 EX 分别为 78.97%、41.41%，本轮最终值较历史 E2 高 0.19、1.37 pp；E2 由 A5000 训练和评测，本轮训练为三段硬件迁移，且本轮 256 题检查点不重新生成，因此该差值为历史背景，不能孤立归因于增加训练题数。

E1 与最终模型的预测/复算文件均逐题一致。原 E1 历史运行与本轮最终评测匹配冻结摘要、CUDA、GPU 型号、软件版本、BF16 合并方式及 E1 权重；显存容量存在差异。最终两集生成耗时合计 417.14 秒，峰值保留显存 17.59 GiB。[最终评测](../../evaluation/baselines/m5-3/score/report.json) · [配对对照](../../evaluation/baselines/m5-3/comparison/comparison.json) · [复用 E1 归档](../../evaluation/baselines/m5-2/e1/score/report.json)

### 实际训练成本与有效信号

| 设备和批次范围 | 题数 | 有效更新 | 生成 token | 训练循环时间 |
|---|---:|---:|---:|---:|
| RTX 4090 · 1–80 | 320 | 58 | 58,163 | 43.22 分钟 |
| RTX 3090 · 81–160 | 320 | 62 | 65,083 | 64.72 分钟 |
| RTX 4090 · 161–377 | 867 | 148 | 171,304 | 138.30 分钟 |
| 合计 | 1,507 | 268 | 294,550 | 246.25 分钟（4.10 小时） |

1,507 组中 402 组有效（26.68%），560 组全对、377 组全错、156 组因争议筛除、12 组参考不可用；实际生成 5,980 条候选，二值正奖 3,510 条。平均生成吞吐 21.45 token/s，每万生成 token 有效组 13.65，生成与更新峰值保留显存分别为 11.99/11.83 GiB。268 次参数更新均有有限正梯度范数，奖励与优势的日志回放一致，标注为零奖的候选无正优势。

[训练报告](../../evaluation/baselines/m5-3/train/report.json) · [组与更新复算](../../evaluation/baselines/m5-3/catalog/training_metrics.json) · [六阶段检查点目录（训练状态，无阶段 EX）](../../evaluation/baselines/m5-3/catalog/checkpoints.json)。前五阶段未重新评测，因此没有本轮逐阶段 EX 或最佳阶段结论。

### 奖励语义抽查与局限

按冻结种子在三来源抽查 12 条执行正奖，其中 6 条有正优势。人工核查发现两条明确语义错误但结果偶然相等的正优势候选（BIRD citeseer 的引用关系误写，SynSQL weather 的报告级分组遗漏），另有一条 SynSQL 平均评分查询可能产生重复加权且本库结果均为 NULL，标为不确定。已用本地只读快照核对其结果与参考相等；该类风险未被原执行奖励筛除。4 条零优势样本语义支持，另 2 条零优势存在多重集或 NULL 口径差异、问句解释仍合理。抽查不是总体错误率估计。正式训练已完成，不回写奖励或改写成绩。M5-4/M5-5 对这种偶然匹配进行有针对性的分析及对照，后续训练前核验筛选修复。

[抽样清单](../../evaluation/baselines/m5-3/catalog/positive_review.jsonl) · [人工判断](../../evaluation/baselines/m5-3/catalog/positive_review_judgments.jsonl) · [抽查汇总](../../evaluation/baselines/m5-3/catalog/positive_review_summary.json)

### 归档与复算

服务器目录为 `/root/text2sql/evaluation/results/m5-3`，六阶段检查点均保留。最终完整 checkpoint-0377 和最终适配器已同步至本地 `training/runs/m5-3-completed`；第 64、128 阶段完整断点此前已同步本地 `training/runs/m5-3-paused-0160`。其余中间检查点的权重、状态摘要已核验且保留于服务器，未重新同步其大文件。最终适配器 SHA-256 为 `4428ff1667ae7435348d58ba7d4b0e7d0b9af25d4052cb09e1362a7546306c77`。本地验证最终完整 optimizer/RNG 状态、1,507 组及 377 批日志，复算对照和两份逐题配对文件与服务器逐字节一致；88 项单元测试通过。GPU 已释放，服务器可关机。

本地复算（不需要 GPU）：

```sh
inputs="$(mktemp -d)"
out="$(mktemp -d)"
tar -xzf evaluation/baselines/m4/m1-inputs.tar.gz -C "$inputs"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m posttrain.m5_grpo_report compare-final   "$inputs" evaluation/baselines/m5-2/e1 evaluation/baselines/m5-3/train   evaluation/baselines/m5-3 evaluation/baselines/m5-3/catalog "$out/comparison"
cmp "$out/comparison/comparison.json" evaluation/baselines/m5-3/comparison/comparison.json
cmp "$out/comparison/spider_pairs.jsonl" evaluation/baselines/m5-3/comparison/spider_pairs.jsonl
cmp "$out/comparison/bird_pairs.jsonl" evaluation/baselines/m5-3/comparison/bird_pairs.jsonl
```

## M5-6 方案选型与完整训练验证

选定**标准 GRPO**，复用 M5-3 从原 E1 遍历冻结的 1,507 道题所得 `checkpoint-0377`。M5-5 的分层惩罚在 Spider 净增 1 题、BIRD 净减 4 题。动态补采在 Spider 持平、BIRD 净减 4 题，同卡约 54 分钟的训练循环与分层惩罚组相近。组合方案相对同卡历史 E2 在两集均退化。M5-4 中关联键、重复计数和值映射错误的逐题证据用于解释结果。现有消融结果支持复用已完成的标准训练。[语义分析](sql-semantic-errors.md) · [消融结果](grpo-ablation.md#正式结果)

| 检查点 | Spider 主 EX | BIRD 内部开发主 EX | BIRD 集合 EX |
| --- | ---: | ---: | ---: |
| 原 E1 起点 | 809/1,032（78.39%） | 210/512（41.02%） | 220/512（42.97%） |
| 末次 checkpoint-0377 | 817/1,032（79.17%） | 219/512（42.77%） | 229/512（44.73%） |
| 主 EX 最佳阶段 | 未确定 | 未确定 | 未确定 |

按已确认的末次评测范围，完整训练只有 `checkpoint-0377` 有冻结分数，前五个检查点仅有训练统计。原 E1 和末次模型均在 RTX 4090 上评测，末次分别净增 8 和 9 道正确题。全程 402 个有效组、268 次更新、294,550 个生成 token，训练循环 246.25 分钟。沿用上面的 CPU 命令重建汇总及两份逐题配对，三份文件均与 M5-3 归档逐字节一致。[配对汇总](../../evaluation/baselines/m5-3/comparison/comparison.json)
