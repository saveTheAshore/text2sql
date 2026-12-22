# R1-6 · BIRD 奖励审计与留出预检

起点为 R1-5 选定的 PT2-3 SFT-42。诊断复用 R1-4 已归档的 768 条候选。留出采样沿用每批 8 题、每题 6 条、温度 1、top-p 1、top-k 0、最多新增 256 token 的配置，批号续接为 16–31，采样种子为 58–73。[实验协议](../../../docs/experiments/difficulty.md) · [起点判定](../r1-5/decision.json) · [留出冻结清单](freeze.json)

## 诊断结果

| 固定组审计 | 原奖励 | 修正奖励 |
| --- | ---: | ---: |
| 混合题与覆盖库 | 24 道、12 库 | 25 道、12 库 |
| 随机正例中确认模型错误 | 1/50 | 1/50 |
| 随机正例中参考有误 | 4/50 | 3/50 |
| 随机正例中未决 | 7/50 | 6/50 |
| 含有问题或未决正优势的已审混合题 | 5/24 | 5/25 |
| 同批已审固定组候选的错误正优势绝对值之和 | 0 | 1.73175 |

先保存 163 条候选的第一遍盲审，再查参考 SQL、Schema 和只读数据库证据。修正奖励抽样新增 23 条候选，沿用相同候选的既有复核。审核由一位审查者完成，仍有争议的候选计为未决。随机正例、可执行负例、混合题和修正新增混合题的抽样口径及重叠单独归档。[首审](diagnostic/blind_initial.jsonl) · [参考复核](diagnostic/blind_judgments.jsonl) · [抽样与优势](diagnostic/audit_summary.json)

参考问题包括把学生人数算成注册次数，以及用客户地址州代替收货城市所属州。一道数 B 成绩学生的题中，有 6 条符合条件的注册记录，但只涉及 5 名学生。修正方案对大小不超过 128 MiB 的源库分别生成行切片与边缘值替换两种临时副本，使用种子 42 和 43，复用 R0 的约束校验。9 个库共生成 18 个有效副本，覆盖 111 条原正奖励候选，另有 3 个库的 27 条正例因副本大小上限未尝试。生成、校验和执行共用约 20.15 CPU 秒。副本生成时先清理外键孤儿，再执行完整性和外键检查，详细删行记录见归档。[修正执行记录](diagnostic/correction_probe.json)

修正撤销 3 条正奖励，语义均未决。它保留原有 24 道混合题，并将一个原来优势全零的组变为混合组。该组两条确认错误的候选因此获得正优势，合计 1.73175。诊断修正条件失败，留出主奖励在采样前锁为原 Spider 执行比较器，BIRD 比较器用于补充报告。[共样本前后比较](diagnostic/audit_summary.json)

## 留出结果与训练判定

RTX 4090 按冻结配置一次生成 768 条候选，共 36,501 个新 token，用时 314.07 秒，峰值分配显存 18.78 GiB。用户专项授权后上传 14 个留出库快照（约 6.1 GiB）、参考记录和评分文件。服务器 CPU 校验 SQLite 快照哈希，先评分前两条并封存分配，再评分余下四条。原始候选、运行元数据、分配和评分全部取回本地。自动审批曾要求分别确认留出输入与评分源码的披露范围，两项授权补充后传输成功。[采样清单](holdout_raw/run.json) · [分配封存](holdout/allocations.json) · [评分](holdout/score_summary.json)

| 留出指标 | 实测 | 冻结门槛 |
| --- | ---: | ---: |
| 固定组正奖励 | 81/512（15.82%） | — |
| 固定组混合题 | 28/128，覆盖 10 库 | 至少 16 题、4 库 |
| 随机正例问题数 | 6/50（1 条模型错误、3 条参考错误、2 条未决） | 最多 2 条 |
| 含有问题或未决正优势的混合题 | 8/28 | 最多 1 道 |
| 执行感知混合题 / 万生成 token | 10.49 | 固定和随机的各 1.2 倍，且高于消融 |

一位审查者完成 182 条留出候选的首轮盲审与参考复核，争议样本计未决。28 道混合题全部审查。41 条正优势候选中有 4 条确认模型错误，正优势绝对值共 4.73115，占已审正优势总量的 10.73%。固定组、随机组、方差优先和去除执行特征的消融分别为 11.64、9.87、9.69 和 10.09 道混合题 / 万 token。执行特征触发 17 道题，并在 1,600 个批次排列中的 623 个改变了分配。事后枚举上界为 15.84 道 / 万 token，超过 13.96 的预设门槛。实际执行感知分配较固定组低 9.81%，较随机组高 6.28%。[盲审复核](holdout/blind_judgments.jsonl) · [留出指标](holdout/score_summary.json)

固定组 GRPO 未通过留出奖励门槛。临时库修正在诊断阶段未入选，自适应采样未达到留出收益标准。R2 仅保留 BIRD Gold 及失败分析。本轮未启动训练。[最终判定](holdout/decision.json)

## 复现命令

在拥有冻结数据、模型、适配器和依赖的工作目录中运行。前两行记录正式留出的冻结与采样命令，要求新的输出目录和冻结文件。从评分命令开始即可使用归档候选复现判定。

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.r1_bird_holdout freeze evaluation/results/r1-6-inputs
HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.r1_bird_holdout_sample evaluation/results/r1-6-inputs evaluation/results/r1-6-raw
HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.r1_bird_holdout score evaluation/baselines/r1-6/holdout_raw evaluation/baselines/r1-6/holdout_raw/sampling.json evaluation/results/r1-6-score-replay
cp evaluation/baselines/r1-6/holdout/blind_judgments.jsonl evaluation/results/r1-6-score-replay/
.venv/bin/python -m posttrain.r1_bird_holdout decide evaluation/results/r1-6-score-replay
```

运行判定前，先将复核结果写入留出评分目录的 `blind_judgments.jsonl`。盲审中保留参考错误与未决，并按冻结门槛计入正奖励问题数。
