# Text-to-SQL · 7B 模型后训练与评测

在单卡上完成 Qwen2.5-Coder-7B-Instruct 的混合数据 QLoRA SFT 和执行奖励 GRPO。统一使用 Spider 开发集 1,032 题和 BIRD Train 内部开发集 512 题评测。SFT 使用 6,573 条样本，标准 GRPO 使用独立题池中的 256 道题。

| 同卡主 EX 变化 | Spider | BIRD Train 内部开发集 |
| --- | ---: | ---: |
| 混合 SFT 相对原始底座 · RTX 4090 | +1.55 个百分点 | +2.54 个百分点 |
| 标准 GRPO 相对 SFT · RTX A5000 | +0.10 个百分点 | +1.37 个百分点 |
| 分层惩罚与动态补采样相对标准 GRPO · RTX A5000 | −0.39 个百分点 | −1.17 个百分点 |

标准 GRPO 的主 EX 为 Spider **78.97%（815/1,032）**、BIRD 内部开发集 **41.41%（212/512）**。分层惩罚与动态补采样提高了单位训练时间的有效组数，两集主 EX 均下降。[完整评测报告与复算命令](docs/experiments/m4-evaluation.md) · [逐题归档与核验记录](evaluation/baselines/m4/)

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `posttrain/` | 7B 基线评测、混合数据构建、QLoRA SFT、GRPO 与报告入口 |
| `runtime/` | Schema 检索、SQL 校验与只读 SQLite 执行器 |
| `evaluation/` | 结果比较、指标汇总与逐题归档 |
| `tests/` | CPU 单元测试 |

实现使用 Python 3.12、PyTorch、Transformers、PEFT、bitsandbytes、TRL、SQLite 与 SwanLab。完整实验配置和结果见 [M4 评测报告](docs/experiments/m4-evaluation.md)，逐题预测及评分归档位于 `evaluation/baselines/`，可在 CPU 上复算。

## 历史实验 · 3B 模型的执行奖励与跨库泛化

**在一张 24 GB RTX A5000 上微调 Qwen2.5-Coder-3B-Instruct，Spider 开发集单次执行准确率从 51.55% 提升到 74.32%。** 第二个训练种子为 73.64%。所有组在相同的 1,032 题上使用同一 CUDA/BF16 推理后端、冻结提示和单次贪心解码。

[双种子训练报告](docs/experiments/sft-training.md) · [SwanLab 看板说明](docs/experiments/sft-training.md#swanlab-展示) · [数据与复现](docs/experiments/posttraining.md) · [版本与许可](docs/README.md#版本与许可)

### 3B 实验结果

从 5,370 道候选中构建[5,352 条监督样本](docs/experiments/sft-data.md)，覆盖 112 个训练库。开发集来自另外 20 个库。报告采用项目单实例执行口径，保留集尚未验收。

| 模型 | 原始 EX | 仅去围栏 EX | 469 对不同问法都答对 |
|---|---:|---:|---:|
| Base | 532/1,032 | 670/1,032 | 189 |
| SFT-42 | 767/1,032 | 767/1,032 | 323 |
| SFT-43 | 760/1,032 | 760/1,032 | 315 |

原始增益有一部分来自格式改善。去除完整 SQL 围栏后，两个种子仍分别提高 9.40 和 8.72 个百分点。[逐题与按库比较](evaluation/baselines/pt2-3/comparison.json)列出改对、改错及按库重采样区间。[历史 MLX 基线](docs/experiments/base.md)保留用于复现。

[CPU 反例试验](docs/experiments/pilot.md)在 8 个留出训练库确认 23 个反例。覆盖优先选择两个实例检出 17 个，随机选择两个的期望为 17.71 个。样本少且只覆盖聚合错误，暂停多实例奖励训练。

Spider 预检中，单模型盲审在 50 条正奖励候选中判定 5 条模型错误。按库留出的 64 题上，执行感知与固定组每万生成 token 分别产生 21.96 和 23.94 个混合组。两个门槛均未通过。[原实验与归档](docs/experiments/research.md#自适应采样预检)

[BIRD 留出审计](evaluation/baselines/r1-6/README.md)有 28/128 道混合题，其中 8 道含有问题或未决的正优势，超过预设上限 1 道。本轮停止 GRPO。[512 题 Gold 续训](evaluation/baselines/r2-1/README.md)使 BIRD 内部开发 EX 从 25.00% 变为 25.78%，按库配对区间含零。

[R2-2 奖励投机回放](evaluation/baselines/r2-2/README.md)中，基础库单实例奖励误奖 22/28 条人工反例，3 个全错组出现正优势。加入人工构造的区分证据后误奖和全错组正优势均为零，14 条正确对照全部获奖。

[R2-3 可靠性筛选](evaluation/baselines/r2-3/README.md)屏蔽这 22 条误奖候选，同时屏蔽 7 条正确改写。旧留出数据在全部参考假定可靠时仅剩 13 条正奖、3 道混合题、2 库，低于 R1-6 门槛。新 BIRD 独立留出库不足，因此停止本轮 GRPO。

### Spider 分区

| 分区 | 问题数 | 数据库数 | 用途 |
|---|---:|---:|---|
| `sft` | 5,370 | 112 | 首轮监督微调候选，筛选后 5,352 条 |
| `feedback` | 1,550 | 28 | 筛选后 128 题预检，另封存 512 题供选做的 Spider Gold 使用 |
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
