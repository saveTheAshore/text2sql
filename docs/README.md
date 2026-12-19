# 文档与代码索引

[项目首页](../README.md) · [主线计划](../PROJECT_PLAN.md) · [后训练实验设计与复现](experiments/posttraining.md)

| 模块 | 文件 |
|---|---|
| 数据准备 | [Spider 与 BIRD 转换](../data/convert_datasets.py) · [样本结构](../data/sample.schema.json) |
| 分区审计 | [分区入口](../posttrain/spider.py) · [冻结清单](../posttrain/spider.lock.json) · [历史测试排除表](../posttrain/seen_test.txt) |
| SQLite | [Schema 检索](../runtime/schema_retrieval.py) · [SQL 校验](../runtime/sql_validation.py) · [只读执行](../runtime/sql_execution.py) |
| 评测协议 | [回放与复现](experiments/evaluation.md) · [提示与评分](../posttrain/protocol.py) · [冻结清单](../posttrain/protocol.lock.json) · [配对统计](../evaluation/paired.py) |
| 基座 | [PT1-3 结果与复现](experiments/base.md) · [逐题预测](../evaluation/baselines/pt1-3/predictions.jsonl) · [分组报告](../evaluation/baselines/pt1-3/report.json) |
| 评测 | [结果比较](../evaluation/result_comparison.py) · [指标汇总](../evaluation/report.py) · [测试](../tests/) |

## 版本与许可

- **Qwen2.5-Coder-3B-Instruct。** 本地缓存提交 `488639f`，Qwen Research License 限非商业研究或评估，商业使用需另行申请许可。原先缺失的第一个分片在 M1-2 开始时已存在，两个分片的 SHA-256 均与缓存记录一致，离线加载通过。
- **Spider。** 归档缓存提交 `4a01bba`，Parquet 快照 `0c35091`，本地数据卡标注 CC BY-SA 4.0。归档和两个 Parquet 文件通过哈希检查，922 个解压文件与归档一致，样本引用的数据库文件均存在。
- **BIRD。** Mini-Dev 1024，缓存提交 `5b256b5`，本地数据卡标注 CC BY-SA 4.0。三种方言各 500 条，哈希与清单一致。核验时没有 SQLite 数据库，执行评测前需补齐。
- **证据范围。** 版本和许可依据本地文件及缓存记录。核验时无法连接上游，在线复核待补。
