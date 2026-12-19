# Text-to-SQL · 3B 模型跨库后训练

**同样一批新数据库上的题目，用 SQL 执行结果给模型反馈，能比直接学习参考 SQL 多答对多少题？**

以 Qwen2.5-Coder-3B-Instruct 为起点，先验证纯英文 Spider 监督微调的收益，再从同一检查点比较继续 SFT 与执行奖励 GRPO。所有模型使用相同的输入和单次贪心解码，按 SQL 在 SQLite 上的执行结果评分。

[实验设计与复现](docs/experiments/posttraining.md) · [任务计划](PROJECT_PLAN.md) · [数据清单](posttrain/spider.lock.json) · [版本与许可](docs/README.md#版本与许可)

## 当前进度

原始 3B 指令模型在 Spider 开发集答对 **534 / 1,032 题（51.74%）**，SQL 可执行率为 68.80%。224 条输出含 Markdown 代码围栏，175 条查询能执行但结果不符。评测按单次原始输出计分。新模型尚未训练。

[基座错误分析与成本](docs/experiments/base.md) · [逐题预测](evaluation/baselines/pt1-3/predictions.jsonl) · [评测协议](docs/experiments/evaluation.md)

| 分区 | 问题数 | 数据库数 | 用途 |
|---|---:|---:|---|
| `sft` | 5,370 | 112 | 首轮监督微调 |
| `feedback` | 1,550 | 28 | 继续 SFT 和执行奖励训练的共同题池 |
| `dev` | 1,032 | 20 | 开发、选型和错误分析 |
| `reserve` | 1,447 | 40 | 冻结方案后一次性评估 |

## 本地复现数据审计

使用 Python 3.12。按[数据准备说明](docs/experiments/posttraining.md#数据准备)解压 Spider 1.0 后，在仓库根目录运行。已有匹配的 `data/processed/spider.jsonl` 可跳过转换。

```sh
uv sync --locked --python 3.12
.venv/bin/python -m data.convert_datasets spider
.venv/bin/python -m posttrain.spider
.venv/bin/python -m unittest discover -s tests
```

校验仅需 CPU、Spider 标注与 SQLite 文件。入口会检查样本来源、数据库哈希、分区交集和成员清单。新流程只通过 [posttrain.spider](posttrain/spider.py) 读取冻结分区。

准备好本地分词器后，执行 `HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.check_protocol` 可复核输入和开发集参考结果。[评测清单](posttrain/protocol.lock.json)

执行 `HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.base_report` 可从归档的生成 token 重新评分，无需加载权重。

## 为什么重做对照

在[旧固定评测](docs/experiments/posttraining.md#旧实验为什么值得重做)的 360 道 Spider 题上，基座加 BM25 答对 261 道，混合 SFT 答对 278 道。继续 DPO 后答对 255 道，继续 GRPO 后答对 275 道。旧 GRPO 的 800 个题组中有 647 组全对，只有 123 组同时出现正确和错误答案。这批训练题曾用于 SFT。

新实验把第二阶段的数据库从首轮 SFT 中留出，单独测量新数据与优化方法各自的收益。旧固定评测覆盖了全部 40 个测试库，保留集只承诺与本轮训练、开发分库，并排除旧题及可识别的重复题。所有成绩均按项目口径报告。
