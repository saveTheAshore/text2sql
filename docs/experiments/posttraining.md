# 3B 模型的英文跨库后训练

[项目首页](../../README.md) · [冻结清单](../../posttrain/spider.lock.json)

## 研究问题与证据

本轮保留英文 Spider 切分、3B 指令模型、单次生成协议和监督数据。[研究方案](research.md)记录论文与代码核查、基座误奖实例、验证器选择、组内优势重放及训练停止条件。当前研究目标是在固定生成预算下，检验 SQL 执行信息能否帮助分配追加采样次数，并提高新库上的单次执行准确率。

### 旧实验为什么值得重做

清理前已从旧 A–E 逐题记录中筛选 Spider，按样本 ID 配对。四组均使用 BM25 和 96 个新 token 上限。C2 曾从含销售数据的 C1 继续训练，以下分数只能描述旧流程。旧模型、逐题输出和训练日志已删除，仅保留汇总和防止重复评测所需的题号。

| 旧模型 | 正确 / 360 | 执行准确率 | 对照 | 改对 / 改错 | 净提升 / 净下降的库数 |
|---|---:|---:|---|---:|---:|
| B 原始指令模型 | 261 | 72.50% | — | — | — |
| C2 混合 SFT | 278 | 77.22% | B | 35 / 18 | 15 / 5 |
| D 接 DPO | 255 | 70.83% | C2 | 14 / 37 | 6 / 19 |
| E 接 GRPO | 275 | 76.39% | C2 | 0 / 3 | 0 / 3 |

E 在旧 Spider 开发集比 C2 多答对 8 题，在固定集却净少 3 题。清理前复核的训练日志显示，800 个题组中 647 组全对、123 组对错并存、30 组全错。题目选自 C2 训练池，模型可能记住了题目。原方案调整难题比例仍会混入熟悉度因素。因此从原始指令模型新建适配器，先隔离数据库，再衡量执行反馈的价值。旧 DPO 配方停止投入，这组结果不能推广到所有偏好优化方法。

### 参考工作与采用范围

初始方案参考 [CodeS](https://arxiv.org/abs/2402.16347) 的 Schema 输入与生成模型微调思路。项目使用现有权重和统一提示，省去 SQL 增量预训练及单独的 Schema 分类器。强化学习、实例生成和验证方法见[调研与实现取舍](research.md#论文与实现取舍)。

## PT1-1 数据与切分

### 数据准备

使用 [Spider 1.0](https://yale-lily.github.io/spider) 的含已公开 test 标注及数据库的版本。请按[原项目](https://github.com/taoyds/spider)要求引用。当前机器上的 `data/raw/spider/spider_data.zip` 的 SHA-256 为 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`。解压后应有 `data/raw/spider/spider_data/` 下的 train_spider、train_others、dev、test、tables 等 JSON 文件和 database、test_database 两个目录。只含问题和 SQL 的 Parquet 不够。

从仓库根目录运行。已有环境、已解压数据和已转换快照可直接从校验命令开始。

```sh
uv sync --locked --python 3.12
shasum -a 256 data/raw/spider/spider_data.zip
unzip -nq data/raw/spider/spider_data.zip 'spider_data/*' -d data/raw/spider
.venv/bin/python -m data.convert_datasets spider
.venv/bin/python -m posttrain.spider
.venv/bin/python -m posttrain.spider --print-lock | cmp - posttrain/spider.lock.json
.venv/bin/python -m unittest discover -s tests
```

[转换器](../../data/convert_datasets.py)以只读 SQLite 运行参考查询，上限 10,000 行。[分区入口](../../posttrain/spider.py)验证数据、文件和成员后，通过 `from posttrain.spider import load_split` 和 `load_split("sft")` 读取单个分区。默认命令只验证，`--print-lock` 只打印候选清单。遇到差异先排查来源、SQLite 版本与行序，保留已冻结清单。

### 选择规则

1. 仅用 `train_spider` 的 7,000 条作为训练候选。`train_others` 来自另外六个库，本轮控制来源，排除其 1,659 条。所有分区只认 Spider 英文样本，保留原始行号和版本。
2. 训练库按字符串 `42:<db_id>` 的 SHA-256 升序排列，库名包含 `spider/` 前缀。前 28 库留给第二阶段，其余 112 库用于首轮 SFT。划分时不看模型表现。第二阶段仍属于训练，不能用作泛化评分。
3. 训练候选剔除 9 条参考异常、39 条与完整 dev/test 问句重叠的样本、32 条训练池内部重复问句。问句采用 NFKC、大小写折叠和单词序列比对，重复时按样本 ID 保留第一条。相同 SQL 的不同问法可以留在同一分区。
4. 开发集 1,034 条剔除 2 条参考异常。旧 A–E 逐题记录各有相同的 360 个 Spider 测试 ID，和当时的固定名单一致。只提取原始记录号放入[排除表](../../posttrain/seen_test.txt)。测试 2,147 条中排除这 360 条、8 条参考异常和 332 条问句或同库规范化 SQL 重叠的记录。保留集全部来自原 test_reserve。审计仅读取成员、参考和历史产物，未对保留集生成新预测。
5. 四个分区两两检查样本 ID、库名、SQLite 文件 SHA-256 和规范化问句，任一重叠即停止。清单锁定全量 JSONL 哈希、历史排除表哈希、分区数据库列表与有序 ID 哈希。训练时无需旧销售数据、旧切分构建器、旧模型或在线服务。

| 分区 | 题数 | 库数 | 参考空结果 | 超过 1,000 行 | 外键元数据告警题数 |
|---|---:|---:|---:|---:|---:|
| sft | 5,370 | 112 | 139 | 22 | 78 |
| feedback | 1,550 | 28 | 115 | 10 | 0 |
| dev | 1,032 | 20 | 49 | 10 | 0 |
| reserve | 1,447 | 40 | 38 | 4 | 54 |

**边界。** 旧固定集已覆盖全部 40 个测试库。保留集与本轮训练和开发库隔离，历史上这些库已被评估。问句规范化无法排除语义改写，公开数据也可能进入过基座预训练。保留集中的不同问法会相关，统计时按库聚类。执行相同可能源自空结果或巧合，不能据此保证语义等价。

**本轮验证。** 从原始数据重建 11,840 条，11,821 条有完整参考结果，19 条异常。新旧 JSONL 的 SHA-256 一致。两次生成清单逐字节一致。清理旧训练、销售和演示模块后，剩余 26 项单元测试全部通过，其中 6 项覆盖新分区。Spider 和 BIRD 转换结果与清理前逐字节一致。[PT1-2 评测协议与回放](evaluation.md)已核对行数上限、无效外键、生成约束和配对统计。

## 后续实验协议

[PT1-3 原始模型开发基线](base.md)为 534/1,032（51.74%）。[PT2-1 监督数据](sft-data.md)已冻结 5,352 条。评测主指标保留原始输出，剥离围栏仅用于[格式诊断](research.md#基座复查)。

PT3 的 [Spider 奖励与采样预检](research.md#自适应采样预检)均未通过。R1 先准备 BIRD Train，直接使用已有 Spider SFT-42 预检。R2 以 BIRD Gold 为同题监督对照，PT5-2 可单独评估新增 Spider 标注的收益。[实验方案](difficulty.md)
