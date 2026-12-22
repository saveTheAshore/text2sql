# M1-1 · 7B CUDA 基线端到端验证

## 模型与评测配置

用户确认改用 [官方 Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) BF16 原模型。固定官方提交 `c03e6d358207e414f1eca0bb1891e29f1db0e242`，模型采用 Apache-2.0 许可。四个权重分片的 LFS SHA-256 已封存，CPU 云主机已经完成官方模型下载及逐文件校验。此前本地 4-bit 下载按用户要求中断。

## CPU 云主机准备

- 服务器模型目录为 `/root/text2sql/models/Qwen2.5-Coder-7B-Instruct`。四个 BF16 权重分片及七个配置/分词器文件全部匹配冻结清单，权重合计 15,231,271,864 字节。
- 官方源直传遇到网络中断，使用 ModelScope 同哈希权重分段续传，并按用户要求通过本地下载与增量上传补齐剩余分片。完成后删除服务器的临时分段、测速文件、失败下载残留及下载辅助日志。
- 应用户要求清理服务器旧 3B 底座、PT2 训练目录及 R2-1 Gold 训练目录，删除前核对 SFT-42、SFT-43 和 Bird Gold 最终适配器与本地归档的哈希一致，释放约 6.43 GiB。服务器已安装 Torch 2.7.1、Transformers 4.53.3、Accelerate 1.8.1，磁盘剩余约 124 GiB。
- 后续仅使用 7B 主线，已归并旧实验工作区。6 份关键历史输出与本地归档一致；48 个原始数据库文件均匹配冻结哈希，其中 28 个 BIRD 库迁入 `/root/text2sql/data/raw/bird/train/databases`，20 个 Spider 文件在主项目已有相同副本。删除五个旧实验目录 `text2sql-pt2`、`text2sql-pt3-2`、`text2sql-r1-4`、`text2sql-r1-6-score`、`text2sql-r2-1` 以及主项目过时的 `evaluation/results`、`data/splits`。保留主项目数据、环境和 7B 模型，整理后磁盘可用约 125 GiB。
- 本机也已准备完整官方 BF16 模型，四个权重分片及七个配置/分词器文件全部匹配冻结哈希，临时中转文件已清理。本机磁盘可用约 219 GiB，后续可直接使用官方分词器做 CPU 评分。

| 配置 | 值 |
| --- | --- |
| 推理后端 | Transformers CUDA、BF16、SDPA |
| 解码 | 单次贪心，最多生成 256 token，沿用冻结停止符 |
| 批量 | 8 |
| 执行 | SQLite 只读、2 秒超时、10,000 行上限 |
| 评分 | 项目 Spider 比较器为主，BIRD 集合比较器另报 |

模型权重四分片合计 15,231,271,864 字节，约 14.19 GiB。以最长输入 1,512 token、最多生成 256 token、8 条并发计算，28 层、4 个 KV head、128 head dim 的 BF16 KV 缓存理论上限约 0.76 GiB，另有预填充及运行时开销。当前 Mac M5 配备 16 GiB 统一内存，无法为原始 BF16 权重和运行时提供充足余量。

## CUDA 实测与 CPU 评分

2026-12-21 在服务器单卡运行。驱动报告 NVIDIA GeForce RTX 4090、49,140 MiB 显存、计算能力 8.9、驱动 550.127.05。服务端使用 Python 3.12.15、PyTorch 2.7.1（CUDA 12.6）、Transformers 4.53.3 和 Accelerate 1.8.1。GPU 模式下重新核验持久化模型目录，四个原始 BF16 权重分片及七个配置和分词器文件均通过冻结 SHA-256 校验。11 个文件校验通过后才加载模型，所有参数均在 GPU 上并保持 BF16。[推理日志](smoke/inference.log) · [运行记录](smoke/generation/run.json)

| 实测指标 | Spider | BIRD Train 内部开发 |
| --- | ---: | ---: |
| 题数 | 8 | 8 |
| 主 EX | 3/8（37.5%） | 4/8（50.0%） |
| BIRD 集合口径 EX | — | 4/8（50.0%） |
| 可执行率 | 8/8（100%） | 7/8（87.5%） |
| 执行完成但结果不同 | 5 | 3 |
| SQL 校验失败 | 0 | 1 |
| 输入 token | 5,057 | 7,683 |
| 生成 token（含结束符） | 360 | 445 |
| 生成阶段耗时 | 4.51 秒 | 5.41 秒 |
| 每秒题数 | 1.78 | 1.48 |
| 每秒生成 token | 79.91 | 82.31 |
| PyTorch 峰值已分配显存 | 15.67 GiB | 16.47 GiB |
| PyTorch 峰值保留显存 | 15.92 GiB | 17.20 GiB |

16 题均以结束符停止，无生成截断、SQL 执行错误或超时。批次耗时包含张量准备、生成和结果写入，显存为生成阶段 PyTorch CUDA 分配器计数，含驻留权重。两套样本各取输入长度分布的四个位置及最长四题，EX 仅用于端到端验证。全量 E0 成绩由 M1-2 交付。[评分汇总](smoke/score/report.json) · [Spider 逐题预测](smoke/score/spider_predictions.jsonl) · [BIRD 逐题预测](smoke/score/bird_predictions.jsonl)

按 Spider 的 129 批和 BIRD 的 64 批分别乘本集实测批次耗时，预计生成 9.69 和 5.77 分钟，合计 15.45 分钟。小批量实测模型加载 41.02 秒，服务器推理命令墙钟耗时 100.81 秒，包含启动、权重校验和加载。加计同等一次性开销，全量 GPU 推理约 17 分钟，另计传输与 CPU 评分。正式批次按输入长度排序，每批生成耗时还受最长输出影响。

原始 token 已归档。本机分别用原冻结输入和重新构造的输入评分，逐题 SQL、状态、汇总指标和文件 SHA-256 均一致。重建时 34 个数据库哈希通过，1,544 条参考 SQL 全部回放匹配。CPU 评分环境为 Python 3.12.15、SQLite 3.53.1、Transformers 4.53.3、tokenizers 0.21.4 和 sqlglot 27.0.0。全仓 80 项测试通过。[Spider 原始 token](smoke/generation/spider_tokens.jsonl) · [BIRD 原始 token](smoke/generation/bird_tokens.jsonl)

## 本地验证结果

[冻结清单](freeze.json)保存模型、分词器、历史协议、题单、参考结果摘要及小批量成员。复用 R2-1 两套开发集，按 7B 官方分词器重新构造提示并与旧冻结输入逐条比对。

| 指标 | Spider | BIRD Train 内部开发 |
| --- | ---: | ---: |
| 题数 | 1,032 | 512 |
| 数据库数 | 20 | 14 |
| 输入 token 数 | 406,288 | 292,307 |
| 最长输入 | 981 | 1,512 |
| 与 3B 冻结输入不同的题数 | 0 | 0 |
| 数据库哈希校验通过 | 20/20 | 14/14 |
| 参考 SQL 完整回放匹配 | 1,032/1,032 | 512/512 |
| 超时 | 0 | 0 |

已用同一批小样本对应的 R2-1 SFT-42 历史生成 token 做 CPU 评分回归。16 条解码文本、执行状态和可执行性均与历史归档一致。

## 复算与复现

本地已有官方分词器目录 `models/Qwen2.5-Coder-7B-Instruct`。用已生成的冻结输入从归档 token 复算，评分入口校验逐题成员、题单、数据库和原始 token 的摘要。

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.m1_baseline score \
  evaluation/results/m1-1-bf16-inputs evaluation/baselines/m1-1/smoke/generation \
  evaluation/results/m1-1-rescore
cmp evaluation/results/m1-1-rescore/spider_predictions.jsonl evaluation/baselines/m1-1/smoke/score/spider_predictions.jsonl
cmp evaluation/results/m1-1-rescore/bird_predictions.jsonl evaluation/baselines/m1-1/smoke/score/bird_predictions.jsonl
```

如需从原始数据重建，使用下列命令，再将复算命令中的输入目录换为 `evaluation/results/m1-1-rebuild`，并选一个新的评分输出目录。重建会记录本次参考回放用时，复算前复制归档清单以匹配原运行的清单摘要。评分入口仍会按清单核验重建后的提示、参考结果和数据库。

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.m1_baseline prepare evaluation/results/m1-1-rebuild
cp evaluation/baselines/m1-1/freeze.json evaluation/results/m1-1-rebuild/freeze.json
```

服务器使用仓库 CUDA 训练依赖环境（Transformers 4.53.3、Torch 2.7.1、Accelerate 1.8.1 或经过记录与验证的兼容版本）。按固定提交下载官方模型。

```sh
hf download Qwen/Qwen2.5-Coder-7B-Instruct --revision c03e6d358207e414f1eca0bb1891e29f1db0e242 --local-dir models/Qwen2.5-Coder-7B-Instruct
```

在服务器同步仓库代码及冻结输入目录中的 `freeze.json`、`spider_prompts.jsonl` 和 `bird_prompts.jsonl`，用下列命令重新生成同一批 16 题。参考 SQL、参考结果和数据库用于本机 CPU 评分。服务器入口会校验权重、配置、分词器文件摘要与冻结提示，并记录原始 token 和运行指标。[M1 基线入口](../../../posttrain/m1_baseline.py)

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -u -m posttrain.m1_baseline infer evaluation/results/m1-1-bf16-inputs evaluation/results/m1-1-smoke --smoke
```

将生成目录取回本地，并在复算命令中指定该目录和新的评分输出目录。M1-2 使用同一推理入口，省去 `--smoke` 后按冻结清单评测全部 1,544 题。
