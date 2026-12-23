# Text-to-SQL · 7B 语言模型后训练

基于 Qwen2.5-Coder-7B-Instruct 构建可执行 SQL 生成系统，覆盖多源训练数据构建、单卡 QLoRA 监督微调、基于 SQL 执行结果的 GRPO 强化学习，以及统一的模型评测与误差分析。

**Python · PyTorch · Transformers · PEFT · TRL · SQLite · SwanLab**

## 实验结果

在冻结的 Spider 开发集（1,032 题）和 BIRD Train 内部开发集（512 题）上，标准 GRPO 模型的执行准确率（EX）达到 **78.97%** 和 **41.41%**。

| 模型 | 评测 GPU | Spider EX | BIRD 内部开发 EX |
| --- | --- | ---: | ---: |
| E0 · 原始 7B Instruct | RTX 4090 | 76.84% | 38.48% |
| E1 · 混合数据 QLoRA SFT | RTX 4090 | 78.39% | 41.02% |
| E1 · 同一 SFT 适配器 | RTX A5000 | 78.88% | 40.04% |
| E2 · 标准 GRPO | RTX A5000 | **78.97%** | **41.41%** |
| E3 · 分层惩罚 + 动态补采样 | RTX A5000 | 78.59% | 40.23% |

- 混合 SFT 相对原始底座分别提升 **1.55、2.54 个百分点**（RTX 4090）。
- 标准 GRPO 相对同卡 SFT 分别提升 **0.10、1.37 个百分点**（RTX A5000）；BIRD 复算受执行超时边界影响，增益为 1.17 个百分点。
- E3 每 GPU 小时有效组数由 72.79 增至 82.66，但两集 EX 下降，记录了采样效率与准确率之间的实际权衡。

所有模型采用同一冻结题单、提示模板、单次贪心解码及执行评分；BIRD 数据来自 Train 按库划分的内部开发集，成绩采用项目主 EX 口径。

[完整评测报告](docs/experiments/m4-evaluation.md) · [原始评分与复算归档](evaluation/baselines/m4/) · [冻结评测协议](evaluation/baselines/m1-1/README.md)

## 方法与实现

```mermaid
flowchart TD
    A[Spider / BIRD Train / SynSQL] --> B[分库、去重与参考 SQL 回放]
    B --> C[6,573 条 SFT 样本]
    B --> D[1,508 道独立 GRPO 预留题]
    C --> E[QLoRA SFT]
    E --> F[GRPO]
    D -->|正式训练选取 256 题| F
    F --> G[每题采样 4 条 SQL]
    G --> H[SQL 校验与只读执行]
    H --> I[二值奖励、过滤与组内优势]
    I --> F
    E --> J[冻结开发集评测]
    F --> J
    J --> K[EX、逐题得失与资源统计]
```

| 模块 | 实现要点 | 代码 |
| --- | --- | --- |
| 数据工程 | 三来源混合、分库隔离、题单互斥检查、SQL 执行回放与数据哈希 | [m2_data.py](posttrain/m2_data.py) |
| Schema 检索 | 基于 BM25 的数据库 Schema 检索，构造问题与 Schema 提示 | [schema_retrieval.py](runtime/schema_retrieval.py) · [protocol.py](posttrain/protocol.py) |
| 监督微调 | NF4 量化、LoRA、SQL 目标 token 掩码，支持长样本训练和适配器重载 | [m2_e1.py](posttrain/m2_e1.py) |
| 强化学习 | 每题 4 个候选，结果匹配二值奖励，过滤争议组及全同奖励组，记录有效更新 | [m3_grpo.py](posttrain/m3_grpo.py) |
| 执行安全与评分 | SQL 结构校验、只读 SQLite、超时和结果行数上限、结果比较 | [sql_execution.py](runtime/sql_execution.py) · [result_comparison.py](evaluation/result_comparison.py) |
| 评测与复算 | 按题目 ID 对齐评测记录，汇总 EX、可执行率、错误类别和资源成本 | [m4_report.py](posttrain/m4_report.py) |

正式 SFT 训练峰值保留显存为 19.01 GiB，训练命令耗时 45.76 分钟。标准 GRPO 使用 256 道独立训练题、49 次有效更新，在 RTX A5000 上累计训练循环耗时 62.64 分钟。训练期间通过 SwanLab 与原始日志追踪配置及逐步指标。

## 快速复算

安装 [uv](https://docs.astral.sh/uv/) 和 Python 3.12，在仓库根目录执行以下命令。归档汇总复算只需 CPU、Python 环境和仓库内的冻结输入及逐题评分。

```sh
uv sync --locked --python 3.12
archive=evaluation/baselines/m4
mkdir -p evaluation/results
work=$(mktemp -d evaluation/results/m4-replay.XXXXXX)
mkdir "$work/inputs"
tar -xzf "$archive/m1-inputs.tar.gz" -C "$work/inputs"
.venv/bin/python -m posttrain.m4_report "$work/inputs" \
  evaluation/baselines/m1-2 evaluation/baselines/m2-3 "$archive/e1-a5000" \
  "$archive/e2" "$work/rebuilt" --e3 "$archive/e3"
cmp "$archive/summary.json" "$work/rebuilt/summary.json"
```

复算已覆盖 12,352 条归档评分记录。重新执行 SQL、构建训练样本或训练模型，需要另外准备对应数据集、SQLite 快照及模型权重。

[数据准备](docs/experiments/posttraining.md#数据准备) · [混合数据构建](docs/experiments/m2-data.md) · [QLoRA 训练](docs/experiments/m2-e1.md) · [GRPO 训练](docs/experiments/m3-e2.md)

## 仓库导航

| 目录 | 内容 |
| --- | --- |
| [`data/`](data/) | 数据转换、采样来源与格式定义 |
| [`runtime/`](runtime/) | Schema 检索、SQL 校验、SQLite 执行 |
| [`posttrain/`](posttrain/) | 数据构建、SFT、GRPO 与实验复现入口 |
| [`evaluation/`](evaluation/) | 执行结果比较、评测报告和实验归档 |
| [`tests/`](tests/) | 单元测试与奖励反例回归 |
| [`docs/`](docs/) | 实验设计、训练报告与复现说明 |

完整文档见[文档索引](docs/README.md)。此前 3B 的双种子 SFT、跨库泛化及奖励投机反例见 [3B 历史实验](docs/experiments/3b-overview.md)。模型和数据版本及许可见[版本与许可](docs/README.md#版本与许可)。
