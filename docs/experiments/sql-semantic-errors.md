# M5-4 · SQL 语义错误分析

## 冻结评测的逐题得失

使用 M1 冻结的 Spider 开发集 1,032 题和 BIRD Train 按库切分的内部开发集 512 题。按题目 ID、数据库和提示哈希核对全部首次评分，并校验逐题文件摘要、状态分布、正确数和可执行数。M5-2 选定的起点是原 E1。两个 GRPO 运行均从该适配器独立启动，已核对适配器摘要。下表采用冻结主 EX，正负变化按未舍入的题数换算。[冻结协议](../../evaluation/baselines/m1-1/freeze.json) · [配对计数与状态迁移](../../evaluation/baselines/m5-4/summary.json)

| 数据集 | 起点 → 模型 | 正确题数 | 主 EX 变化（pp） | 改对 | 退化 | 持续失败 | 持续正确 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spider | E1 → 扩大版 SFT · 4090 | 809 → 800 | −0.87 | 29 | 38 | 194 | 771 |
| BIRD 内部开发 | E1 → 扩大版 SFT · 4090 | 210 → 211 | +0.20 | 27 | 26 | 275 | 184 |
| Spider | E1 → 历史 E2（256 题）· A5000 | 814 → 815 | +0.10 | 8 | 7 | 210 | 807 |
| BIRD 内部开发 | E1 → 历史 E2（256 题）· A5000 | 205 → 212 | +1.37 | 10 | 3 | 297 | 202 |
| Spider | E1 → 完整题池 GRPO · 4090 | 809 → 817 | +0.78 | 19 | 11 | 204 | 798 |
| BIRD 内部开发 | E1 → 完整题池 GRPO · 4090 | 210 → 219 | +1.76 | 13 | 4 | 289 | 206 |
| Spider | 历史 E2 → 完整题池 GRPO · A5000 → 4090 | 815 → 817 | +0.19 | 13 | 11 | 204 | 804 |
| BIRD 内部开发 | 历史 E2 → 完整题池 GRPO · A5000 → 4090 | 212 → 219 | +1.37 | 15 | 8 | 285 | 204 |

BIRD 集合 EX 在四组对照中依次为 +1.17、+1.17、+1.76、+1.56 pp。完整题池 GRPO 的 Spider 可执行率提高 0.10 pp，BIRD 可执行率降低 0.59 pp。历史 E2 使用 A5000 训练及评测、处理 256 题并更新 49 次。完整题池训练经 4090、3090、4090 三段，处理 1,507 题并更新 268 次，最终在 4090 评测。按 M5-3 审查时确定的评测范围，256 题中间点使用已评测的历史 E2 作为对照。历史 E2 至完整题池的逐题迁移同时受到硬件、训练运行和题量差异影响，无法单独归因于扩大题池。[扩大版 SFT](m5-sft.md) · [历史 E2](m3-e2.md#全程-transformers-正式结果) · [完整题池 GRPO](m5-grpo.md)

## 开发集人工抽查

按对照、数据集及训练前后状态分层。改对抽查原模型的错误 SQL，退化和持续失败抽查对照模型的错误 SQL。各层只从该侧执行成功且结果不同的候选抽取，按 `SHA-256("43/" + sample_id)` 排序取前两条。抽查含 36 个对照记录、23 道不同题。同一题可出现在多个对照。跨卡的历史 E2 与完整题池 GRPO 直接对照只统计逐题得失。下表以“抽中数／可抽执行结果不同数”记分母，各状态全量数见上表。[抽查样本与原始 SQL](../../evaluation/baselines/m5-4/review_sample.jsonl) · [逐条人工判断](../../evaluation/baselines/m5-4/review_judgments.jsonl)

| 对照 | 数据集 | 改对 | 退化 | 持续失败 |
| --- | --- | ---: | ---: | ---: |
| E1 → 扩大版 SFT | Spider | 2/19 | 2/37 | 2/175 |
| E1 → 扩大版 SFT | BIRD 内部开发 | 2/18 | 2/19 | 2/242 |
| E1 → 历史 E2 | Spider | 2/6 | 2/6 | 2/181 |
| E1 → 历史 E2 | BIRD 内部开发 | 2/3 | 2/3 | 2/252 |
| E1 → 完整题池 GRPO | Spider | 2/16 | 2/8 | 2/176 |
| E1 → 完整题池 GRPO | BIRD 内部开发 | 2/8 | 2/3 | 2/248 |

按主要差异记录 11 次值映射、5 次表列选择、4 次关联、2 次过滤、2 次嵌套或集合处理、1 次聚合分组、1 次领域知识分歧。另有 10 条记录未能仅凭问句、参考和快照判定语义归因。含重复题和每层固定抽样，计数仅描述这批记录。

- **表和关联键。** Spider 的航空公司题在完整题池 GRPO 中从 `ON T1.Airline = T2.Airline` 改成 `ON T1.uid = T2.Airline`；同库持续失败的机场题仍以 `GROUP BY DestAirport` 统计，遗漏起飞机场。
- **过滤与嵌套。** 历史 E2 把条件 `room_count > 1` 同时施加给 House 和 Apartment，扩大了条件的修饰范围。历史 E2 和完整题池模型均在养猫学生题使用 `SELECT major, age … EXCEPT SELECT major, age …`。参考按 `StuID NOT IN (…)` 排除后再投影，避免把专业、年龄相同的其他学生一起删除。
- **聚合和值映射。** 完整题池 GRPO 把 BIRD 的员工数从 `COUNT(employee_id)` 改为 `COUNT(DISTINCT employee_id)`，消除同一员工多次检查造成的重复计数；它也把满分条件从 `score = 1` 改为 `score = 100`。Tiramisu Kitchen 的两个退化案例把类别写成 `'Low'`、`'High'`，参考使用 `'Low Risk'`、`'High Risk'`。
- **领域知识与未定归因。** 扩大版 SFT 用 `CASE WHEN stnpressure > 1013 …` 推断气压等级，参考返回记录数值。板球问句询问 over 数，`COUNT(DISTINCT Over_Id)` 与参考的 `COUNT(Over_Id)` 对应不同粒度。Spider 的“说中文为官方语言的亚洲国家有哪些城市”中，原始快照回放显示参考和扩大版均返回空集，E1 返回 359 行。库中 Chinese 的官方标记为大写 `'T'`，扩大版的 `'Yes'` 偶然命中空参考；E1 的查询是否完整未另行判定。上述判读保留原冻结分数。[全量抽查记录](../../evaluation/baselines/m5-4/review_judgments.jsonl)

## 训练侧偶然匹配回放

从 M5-3 已归档的正优势抽查中，复放两条明确误奖和一条不确定样本。每条使用现有只读执行器和 R2-2 二值评分函数，先查原训练快照，再查一个有独立预期结果的小型 SQLite 对照库。每题另加入一条等价 SQL 作正控制。三条历史候选的原始优势均约为 +0.866。[训练侧原始抽查](../../evaluation/baselines/m5-3/catalog/positive_review_summary.json) · [SQLite 对照数据](../../evaluation/baselines/m5-4/training_fixtures.json) · [逐条回放，含完整 SQL](../../evaluation/baselines/m5-4/training_replay.json)

| 训练样本 | 原训练快照 | 小型对照库 |
| --- | --- | --- |
| BIRD citeseer `train_index:04154` | 错误查询用 `paper.class_label` 替代引文关系，两条 SQL 均返回 0 | 加入一次符合条件的引文。参考返回 1，错误查询仍返回 0 |
| SynSQL weather `json_index:9019` | 省略报告 ID 分组后，两条 SQL 仍返回相同的两行 | 构造同城、同来源的两份报告。参考返回两行，错误查询合成一行 |
| SynSQL bicycle `json_index:6200` | 半连接改普通连接后，两条 SQL 均返回 NULL | 构造一辆车有两条合格使用统计。参考平均分 5，候选因重复加权返回 4 |

单库评分给三条候选均记 1。要求原快照和对照库都匹配时，三条候选均为 0，三条等价控制均为 1。自行车例展示查询差异在允许重复的实例上会出现，原库是否存在该问题仍未定。该回放验证了已知样例的区分能力，M5-5 若引入筛选修复，应沿用这批训练侧对照和 R2-2，并检验误筛、组内优势和实际更新比例。开发集判读只用于评测和选型。历史训练奖励、检查点及评测分数保留原记录。

## CPU 复算

在仓库根目录运行。配对复算读取已提交归档。训练侧复放另需本地 BIRD 和 SynSQL 原始快照。人工判断按抽查清单顺序归档，可用题目 ID、对照、迁移类别和受查模型逐行连接。

```bash
inputs="$(mktemp -d)"
work="$(mktemp -d)"
archive=evaluation/baselines/m5-4
tar -xzf evaluation/baselines/m4/m1-inputs.tar.gz -C "$inputs"
.venv/bin/python -m posttrain.sql_semantic_report "$inputs" "$work/paired"
.venv/bin/python -m posttrain.sql_reward_replay "$work/training_replay.json"
.venv/bin/python -m posttrain.r2_reward_audit --out "$work/r2-2"
cmp "$work/paired/summary.json" "$archive/summary.json"
cmp "$work/paired/review_sample.jsonl" "$archive/review_sample.jsonl"
cmp "$work/training_replay.json" "$archive/training_replay.json"
```
