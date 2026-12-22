# M1-2 · E0 原模型成绩单

## 全量评测结果

| 数据集 | 题数 | 主 EX | BIRD 集合口径 EX | 可执行率 |
| --- | ---: | ---: | ---: | ---: |
| Spider 开发集 | 1,032 | 793/1,032（76.84%） | — | 1,004/1,032（97.29%） |
| BIRD Train 内部开发集 | 512 | 197/512（38.48%） | 211/512（41.21%） | 454/512（88.67%） |

| 主 EX 失败类型 | Spider | BIRD Train 内部开发 |
| --- | ---: | ---: |
| 执行完成但结果不同 | 211 | 249 |
| SQL 校验失败 | 27 | 52 |
| SQL 执行错误 | 0 | 3 |
| SQL 执行超时 | 1 | 3 |
| 执行结果触及行数上限 | 0 | 8 |
| 生成达到 token 上限 | 0 | 0 |
| 合计 | 239 | 315 |

2026-12-21 在同一台服务器上完成 GPU 生成、CPU 评分和复算。两次评分的 1,544 条逐题记录逐字节一致，汇总一致，冻结题目 ID 无缺失、无重复、无额外项。[评分汇总](score/report.json) · [Spider 逐题 SQL 与执行状态](score/spider_predictions.jsonl) · [BIRD 逐题 SQL 与执行状态](score/bird_predictions.jsonl) · [复算校验](verification.json)

服务器核验了 34 个数据库。2 秒参考回放匹配 Spider 1,032/1,032、BIRD 511/512。BIRD `train_index:02256` 回放两次均超时，单独诊断以 10 秒上限执行，2.83 秒完成且两种比较器均匹配冻结参考。正式评分仍使用归档参考和 2 秒执行上限，该题的预测 SQL 记为超时并计入 512 题分母。[服务器评分日志](scoring.log) · [参考回放记录](verification.json)

## 运行成本

| 实测指标 | Spider | BIRD Train 内部开发 |
| --- | ---: | ---: |
| 输入 token | 406,288 | 292,307 |
| 生成 token（含结束符） | 30,712 | 26,866 |
| 生成阶段耗时（秒） | 223.84 | 178.86 |
| 每秒题数 | 4.61 | 2.86 |
| 每秒生成 token | 137.20 | 150.20 |
| PyTorch 峰值已分配显存 | 15.67 GiB | 16.47 GiB |
| PyTorch 峰值保留显存 | 15.92 GiB | 17.20 GiB |

两集生成阶段合计 402.71 秒。GPU 推理命令墙钟耗时 509.89 秒（8.50 分钟，约 0.1416 GPU 小时），包含权重核验、启动和模型加载，模型加载耗时 53.48 秒。首次 CPU 评分命令耗时 46.60 秒，复算耗时 46.27 秒。[推理日志](inference.log) · [设备、环境及计时](generation/run.json) · [Spider 原始 token](generation/spider_tokens.jsonl) · [BIRD 原始 token](generation/bird_tokens.jsonl)

## 冻结评测配置

E0 使用官方 Qwen2.5-Coder-7B-Instruct 原始 BF16 权重，固定提交 `c03e6d358207e414f1eca0bb1891e29f1db0e242`。Spider 开发集 1,032 题，BIRD Train 内部开发集 512 题，沿用 M1 冻结的成员、提示 token、Schema 检索、参考结果和数据库摘要。BIRD 开发题来自 Train 按库切出的内部开发集。[模型版本](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242) · [冻结清单](../m1-1/freeze.json)

GPU 侧使用 Python 3.12.15、PyTorch 2.7.1、CUDA 12.6、Transformers 4.53.3 和 Accelerate 1.8.1。CPU 评分使用同一 Python 与 Transformers 环境，SQLite 3.53.1、tokenizers 0.21.4 和 sqlglot 27.0.0。[GPU 运行记录](generation/run.json) · [CPU 环境](scoring.log)

| 配置 | 固定值 |
| --- | --- |
| 生成后端 | Transformers CUDA、BF16、SDPA，单卡 RTX 4090 |
| 批次 | 按输入长度降序，每批 8 题 |
| 解码 | 每题一次贪心生成，最多 256 个新 token，结束符 151645 或 151643 |
| 执行 | SQLite 只读、每条 2 秒超时、最多 10,000 行 |
| 比较 | 两集主 EX 均用项目 Spider 比较器，另报 BIRD 集合口径 |

主 EX、集合口径 EX 和可执行率都以各自开发集全部题目为分母。SQL 执行完成后触及行数上限时计为可执行，EX 计错。评分直接使用原始 token 解码的 SQL。

## 复算与重跑

从仓库根目录执行。复用 M1-1 的冻结输入目录。需要重新准备题单时，先按 M1-1 的命令重建并复制归档的冻结清单，以便评分入口用原运行摘要核验提示、参考结果和数据库。[输入重建命令](../m1-1/README.md#复算与复现)

在模型、SQLite 数据库和冻结输入均就绪的服务器上，从归档 token 复算可跳过 GPU 推理。命令会校验源 token 的 SHA-256、每题 ID、停止原因、token 数和数据库哈希。

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python -u -m posttrain.m1_baseline score \
  evaluation/results/m1-1-bf16-inputs evaluation/baselines/m1-2/generation \
  evaluation/results/m1-2-rescore
cmp evaluation/results/m1-2-rescore/spider_predictions.jsonl evaluation/baselines/m1-2/score/spider_predictions.jsonl
cmp evaluation/results/m1-2-rescore/bird_predictions.jsonl evaluation/baselines/m1-2/score/bird_predictions.jsonl
```

重跑全量推理时使用冻结题单和官方模型，输出到新目录。

```sh
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 .venv/bin/python -u -m posttrain.m1_baseline infer \
  evaluation/results/m1-1-bf16-inputs evaluation/results/m1-2-e0-rebuild
```

评分新生成的 token 时，将复算命令中的生成目录改为 `evaluation/results/m1-2-e0-rebuild`，并指定新的评分目录。
