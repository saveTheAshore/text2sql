# 文档与代码索引

[项目首页](../README.md) · [后训练实验设计与复现](experiments/posttraining.md)

## 7B 主线与共同基础

| 模块 | 文件 |
|---|---|
| 7B 最终评测 | [E0–E3 同题报告与复算](experiments/m4-evaluation.md) · [评分归档](../evaluation/baselines/m4/) |
| 7B 数据 | [M2-1 混合 SFT 数据与 GRPO 题池](experiments/m2-data.md) |
| 7B QLoRA | [M2-2 单卡验证](experiments/m2-sft.md) · [M2-3 E1 混合 SFT](experiments/m2-e1.md) |
| 7B GRPO | [M3-1 温度与奖励审计](experiments/m3-grpo.md) · [M3-2 E2](experiments/m3-e2.md) · [M3-3/4 E3](experiments/m3-e3.md) |
| 数据准备 | [Spider 与 BIRD Mini-Dev 转换](../data/convert_datasets.py) · [BIRD Train 转换与分区](../data/bird_train.py) · [样本结构](../data/sample.schema.json) |
| 分区审计 | [分区入口](../posttrain/spider.py) · [冻结清单](../posttrain/spider.lock.json) · [历史测试排除表](../posttrain/seen_test.txt) |
| SQLite | [Schema 检索](../runtime/schema_retrieval.py) · [SQL 校验](../runtime/sql_validation.py) · [只读执行](../runtime/sql_execution.py) |
| 评测协议 | [回放与复现](experiments/evaluation.md) · [提示与评分](../posttrain/protocol.py) · [冻结清单](../posttrain/protocol.lock.json) · [配对统计](../evaluation/paired.py) |
| 评测 | [结果比较](../evaluation/result_comparison.py) · [指标汇总](../evaluation/report.py) · [测试](../tests/) |

## 7B 后训练增强实验

| 模块 | 文件 |
|---|---|
| M5-1 · 题单 | [完整题池与预算](experiments/m5-plan.md) · [冻结归档](../evaluation/baselines/m5-1/) |
| M5-2 · 扩大版 SFT | [同卡评测与 GRPO 起点选型](experiments/m5-sft.md) · [评分归档](../evaluation/baselines/m5-2/) |
| M5-3 · 完整题池 GRPO | [最终结果、训练成本与复算](experiments/m5-grpo.md) · [逐题评分与训练日志](../evaluation/baselines/m5-3/) |
| M5-4 · SQL 语义错误 | [逐题得失、分层抽查与训练侧回放](experiments/sql-semantic-errors.md) · [复算归档](../evaluation/baselines/m5-4/) |
| M5-5 · 消融 | [分层惩罚与动态补采样](experiments/grpo-ablation.md) |
| M5-6/M5-7 · 选型与汇总 | [M5 增强实验总报告及复算入口](experiments/enhancement-evaluation.md) |

## 3B 历史实验与奖励可靠性研究

[历史实验总览](experiments/3b-overview.md)

| 模块 | 文件 |
|---|---|
| 历史奖励审计 | [R1-6 留出审计](../evaluation/baselines/r1-6/README.md) · [BIRD Gold](../evaluation/baselines/r2-1/README.md) · [R2-2 投机反例与二值奖励回放](../evaluation/baselines/r2-2/README.md) · [R2-3 可靠性筛选与停止判定](../evaluation/baselines/r2-3/README.md) |
| 研究路线 | [论文、开源实现与基座复查](experiments/research.md) · [自适应采样预检](experiments/research.md#自适应采样预检) · [训练对照](experiments/research.md#训练对照) · [资源预算](experiments/research.md#资源与交付) |
| 新版实验 | [数据难度、执行奖励与 GRPO](experiments/difficulty.md) · [训练条件](experiments/difficulty.md#训练条件) · [单卡预算](experiments/difficulty.md#单卡预算) |
| BIRD 参考回放 | [冻结题单与复现](../evaluation/baselines/r1-3/README.md) · [清单](../evaluation/baselines/r1-3/bird.json) |
| BIRD 诊断采样 | [R1-4 候选与回放](../evaluation/baselines/r1-4/README.md) · [生成入口](../posttrain/r1_bird_sample.py) · [评分入口](../posttrain/r1_bird_score.py) |
| 反例试验 | [R0-2 结果与复现](experiments/pilot.md) · [选择与检验](../posttrain/pilot.py) · [实例生成](../posttrain/pilot_instances.py) · [变换与选择算法](../posttrain/pilot_queries.py) · [归档](../evaluation/baselines/r0-2/) |
| 基座 | [PT1-3 结果与复现](experiments/base.md) · [逐题预测](../evaluation/baselines/pt1-3/predictions.jsonl) · [分组报告](../evaluation/baselines/pt1-3/report.json) |
| 监督数据 | [构建与复核](experiments/sft-data.md) · [训练清单](../posttrain/sft.lock.json) · [组批检查](../posttrain/check_sft.py) |
| 监督训练 | [单卡训练与复现](experiments/sft-training.md) · [QLoRA 训练](../posttrain/train_sft.py) · [开发集评分](../posttrain/sft_report.py) |
| PT3 CPU 预检 | [冻结题单与规则](experiments/research.md#自适应采样预检) · [题单审计](../posttrain/pt3.py) · [离线回放](../posttrain/pt3_replay.py) · [冻结清单](../posttrain/pt3.lock.json) |

## 版本与许可

- **Qwen2.5-Coder-7B-Instruct。** 官方仓库提交 `c03e6d358207e414f1eca0bb1891e29f1db0e242`，Apache-2.0 许可。主实验的 E0–E3 使用同一冻结权重。[权重与解码配置](../evaluation/baselines/m1-1/freeze.json)
- **Qwen2.5-Coder-3B-Instruct。** 本地缓存提交 `488639f`，Qwen Research License 限非商业研究或评估，商业使用需另行申请许可。两个分片的 SHA-256 均与缓存记录一致，离线加载通过。
- **Spider。** 归档缓存提交 `4a01bba`，Parquet 快照 `0c35091`，本地数据卡标注 CC BY-SA 4.0。归档和两个 Parquet 文件通过哈希检查，922 个解压文件与归档一致，样本引用的数据库文件均存在。
- **BIRD。** Mini-Dev 1024，缓存提交 `5b256b5`，本地数据卡标注 CC BY-SA 4.0。三种方言各 500 条，哈希与清单一致。核验时未包含 SQLite 数据库，未用于执行评测。
- **BIRD Train。** 已从官网核对训练集链接及 CC BY-SA 4.0 许可，归档了压缩包、标注和 69 个 SQLite 快照的哈希。[核验记录](experiments/difficulty.md#r1--数据与奖励预检)
- **证据范围。** Spider、模型和 Mini-Dev 的版本及许可依据本地文件与缓存记录。
