# M5-2 · 扩充混合 SFT 并选定 GRPO 起点

本轮从 E0 重新训练 QLoRA，沿用原 E1 的训练损失、底座版本和评测协议。先使用 CPU 构建并校验数据，服务器按同一训练配置完成预检和正式一轮训练，使用原 E1 的同卡评测确定后续 GRPO 起点。

## 数据构建

- 原 M2-1 的 6,573 条 SFT 合格记录逐条保留，1,508 道 GRPO 预留题（包括已排除的错误参考）完整保留并与扩充版 SFT 核查 ID、规范化问句及同快照 SQL 指纹。
- Spider 使用冻结 SFT 分区及已有监督回放范围，继续排除与受保护数据库重名的 `formula_1`。
- BIRD 使用原锁定的 Train 训练侧全部 3,828 道候选。先前受服务器快照传输成本影响的 4 个大库及其中 735 道题本轮在本地执行核验。SFT 训练只传输已经 token 化的数据，参考 SQL 和监督目标均须遵守冻结的 2 秒和 10,000 行上限。
- SynSQL 沿用 Apache-2.0 许可、提交 `cca2c84cc3b41afa6b51534762a6a3a4a420baca`、原 32 MiB 前缀及已验证的 45 个 SFT 库。按上游四档难度，在层内固定种子 42 按库轮转取样，新增合格样本与原样本合计目标 4,000 条。保留原 GRPO 题池的独立库，继续筛除与 Spider、BIRD 数据重复的规范化问句、同快照重复合成 SQL、运行时依赖以及目标超长或参考不可执行的题。
- 参考与监督目标执行结果核对、SQLite 校验、Schema 检索、SQL+EOS 编码及监督掩码均调用 M2-1 的实现。新增 SynSQL 的源 SQL 首次在冻结快照执行形成参考结果，再校验规范化监督 SQL 的结果。数据审计不使用开发集预测；数据库与问句元数据只用于检查隔离。

CPU 构建入口为 [m5_sft_data.py](../../posttrain/m5_sft_data.py)。数据仅包含纯 SQL 助手回复和 EOS，沿用原提示，系统、用户和助手前缀标签均为 -100。

## CPU 冻结结果

| 来源 | 原 E1 样本 | 新增 | 扩充后 | 基础 | 中间 | 复杂 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spider | 4,000 | 1,273 | 5,273 | 1,351 | 2,403 | 1,519 |
| BIRD Train | 1,800 | 1,315 | 3,115 | 312 | 1,926 | 877 |
| SynSQL | 773 | 3,227 | 4,000 | 162 | 476 | 3,362 |
| **全部** | **6,573** | **5,815** | **12,388** | **1,825** | **4,805** | **5,758** |

覆盖 184 个实际训练数据库，其中新增纳入 4 个 BIRD 大型库合计 667 题。SynSQL 占比 32.29%。原 SFT 记录 6,573 条逐条核对数据一致，全部 1,508 道独立 GRPO 预留题的样本 ID、规范化问句和同快照规范化 SQL 与扩大版 SFT 的三个交集均为零。验证的候选训练快照共 232 个。

Spider 剔除受保护重名库的 79 题，其余原 SFT 侧合格候选均纳入。BIRD 在原 600 道 GRPO 题和 1,800 道原 SFT 题外，排除 52 道结果截断、34 道参考超时、19 道参考校验失败和 8 道运行时依赖，余下 1,315 道纳入。SynSQL 原 45 个 SFT 库共有 7,006 道前缀候选，按配额追加 3,227 道；未纳入的原 SFT 成员均已通过冻结数据保留，达到配额后停止审计后续候选。所有来源的完整计数见冻结清单。

| token 范围 | P50 | P95 | 最长 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 输入提示 | 655 | 1,436 | 2,927 | 8,774,161 |
| SQL 与 EOS | 48 | 164 | 255 | 736,483 |
| 完整序列 | 719 | 1,504 | 3,055 | 9,510,644 |

所有 12,388 条监督标签、提示哈希和 SQL 解码均通过检查。参考回放检验 SQL 可执行性及规范化前后的结果一致性，语义正确性仍依赖已有源标注及后续抽查。

- [冻结清单](../../evaluation/baselines/m5-2/manifest.json)
- [冻结成员索引](../../evaluation/baselines/m5-2/members.jsonl)
- [算力预算](../../evaluation/baselines/m5-2/budget.json)
- [独立静态校验](../../evaluation/baselines/m5-2/verification.json)

正式训练数据位于本地 `data/processed/m5-2/sft.jsonl`，文件约 101 MiB，SHA-256 为 `5945682bbd6e16b7b5b16c559bafe22b8188d41ec219718e09ad486e25cc4b23`。冻结清单 SHA-256 为 `195b1fee1d6e9993ce33f9bd44d03d09f98cd6d6090ce591d8eaf0fc1c1f0878`。

## 训练预算

实际有效批量 4，共 3,097 次更新；按长度分批预计处理 9,513,728 个补齐后的 token，是 E1 的 4,188,963 个的 2.27 倍。E1 实测训练循环 2,643.74 秒，以相同吞吐估算 M5-2 正式训练约 6,004 秒（1.67 小时）。最大序列 3,055 token 与 E1 一致，故优先使用一张 RTX 4090 24 GB，并通过最长批次预检确定微批量。建议服务器预留约 3 小时，覆盖训练、预检、两组完整评测和评分复算。实际运行时以预检吞吐和显存调整预算。

## 正式训练与同卡评测结果

服务器 RTX 4090 24 GB 从 E0 重新初始化 LoRA，以种子 42 完整训练一轮。3,097 次更新覆盖全部 12,388 条题，累计 9,510,644 个非填充输入 token 和 736,483 个监督 token。训练循环实际耗时 5,838.01 秒（97.30 分钟），含加载等开销的正式训练命令耗时 5,942.73 秒（99.05 分钟）。平均监督损失 0.16805，392 个 LoRA 张量均更新，峰值保留显存 18.99 GiB。

| 数据集与指标 | 原 E1 | 扩大版 SFT | 变化 |
| --- | ---: | ---: | ---: |
| Spider 主 EX | 809/1,032（78.39%） | 800/1,032（77.52%） | −0.87 pp |
| Spider 可执行率 | 1,000/1,032（96.90%） | 1,012/1,032（98.06%） | +1.16 pp |
| BIRD Train 内部开发主 EX | 210/512（41.02%） | 211/512（41.21%） | +0.20 pp |
| BIRD 集合 EX | 220/512（42.97%） | 226/512（44.14%） | +1.17 pp |
| BIRD 可执行率 | 481/512（93.95%） | 480/512（93.75%） | −0.20 pp |

两份模型均在本轮同一 RTX 4090 上使用原 M1 冻结设置、BF16 合并权重、单次贪心生成。原 E1 两集主 EX 均重现 M2-3 历史结果。峰值保留推理显存均为 17.59 GiB，两个开发集生成时间合计分别为 400.85、398.47 秒。

| 数据集 | 改对 | 退化 | 两次都正确 | 两次都失败 | 净增 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spider | 29 | 38 | 771 | 194 | −9 |
| BIRD Train 内部开发 | 27 | 26 | 184 | 275 | +1 |

Spider 的 SQL 校验失败由 31 降至 20，而执行结果不同由 191 增至 212；BIRD 主 EX 净增 1 题，集合 EX 净增 6 题。当前实验未能区分扩大数据量、来源配比变化与难度构成变化的影响。

[正式训练报告](../../evaluation/baselines/m5-2/train/report.json) · [逐步日志](../../evaluation/baselines/m5-2/train/steps.jsonl) · [同卡对照](../../evaluation/baselines/m5-2/comparison/comparison.json) · [原 E1 逐题评分](../../evaluation/baselines/m5-2/e1/score/) · [扩大版逐题评分](../../evaluation/baselines/m5-2/score/)

## GRPO 起点选型

M5-3 使用原 E1 作为起点，选择依据是冻结的主 EX。扩大版 SFT 在 Spider 下降 9 题，在 BIRD 主口径仅增加 1 题，合计净少 8 道正确题。两集整体主 EX 从 65.997% 降至 65.479%，下降 0.52 pp。BIRD 集合口径和 Spider 可执行率的增益也保留在报告中。额外训练一轮需要接近本轮的 GPU 成本，当前结果不足以支持优先增加 SFT 训练轮数，按现有计划进入 GRPO。

选定的原 E1 适配器 SHA-256 为 `bd526446edf4000742055d5471e1edc930e2dfbbfc3dbc578de3a952ba778ec1`，与 M5-1 冻结计划验证的起点一致。扩大版 SFT 权重 SHA-256 为 `a4683fb7dc5e5f64f5379a52ba8643760907018749705f19e0203c4f98269060`，从服务器同步至本地 `training/runs/m5-2/adapter`，作为完整候选模型保留。[机器可读选型](../../evaluation/baselines/m5-2/selection.json)

服务器 17:24:07 完成整条流水线，退出码为 0。两模型、两数据集的两次评分均逐题一致。本地将完整训练/评测归档同步后，在 CPU 上重算三个对照产物，与服务器文件逐字节一致，并复核适配器哈希与逐题预测摘要；80 项单元测试通过。训练和评测已结束，GPU 已释放，可关闭服务器。



2026-12-22 在 NVIDIA RTX 4090 24 GB 单卡完成扩充数据预检，驱动 550.127.05，PyTorch 2.7.1+cu126、Transformers 4.53.3、PEFT 0.16.0、bitsandbytes 0.46.1、TRL 0.20.0、SwanLab 0.10.7。服务器数据包、原 E1 适配器及底座权重通过 SHA-256 核验。

预检测试微批量 1、2、4，选中微批量 4、梯度累积 1。最长批次峰值保留显存 19.59 GiB；短训监督损失从 0.42972 降至 0.10037，token 准确率从 89.75% 升至 97.07%。392 个可训练 LoRA 张量均更新，保存重载后固定样例自回归生成及教师强制结果一致。代表性批次实测 1,643 输入 token/秒，外推 3,097 步约 5,534 秒（1.54 小时）。包含模型加载、扫批、短训和重载的预检命令实际耗时 435.83 秒。

[预检报告](../../evaluation/baselines/m5-2/preflight/report.json) · [预检逐步日志](../../evaluation/baselines/m5-2/preflight/steps.jsonl) · [正式流水线脚本](../../evaluation/baselines/m5-2/run.sh)

服务器独立工作区为 `/root/text2sql/evaluation/results/m5-2/workspace`，于服务器时间 15:26:47 启动正式训练。评测准备时发现共享底座目录缺少 index 文件的 Hugging Face 版本元数据，已在本轮工作区使用 M3-2 历史评测目录保存的原始元数据及指向同一底座权重的文件链接。重新核验 M1 模型身份、两套冻结题单和 SQLite 快照，全部通过。

## 复现入口

本地从仓库根目录执行。SynSQL 原始前缀从已核验的本地下载文件拼接，保存于 `data/raw/synsql/source-prefix-v1.bin`。其 SHA-256 为 `d6773018aa8f923b4107195279495fb378630e80543a2f92a843e75a5c6f0000`。原官方压缩包的 SHA-256 为 `a7ef413ae80a830b8b1c5b54a271e0c49657482fb69ae49479876b45a03dba83`，原 SFT 库快照均继承 M2-1 冻结摘要。若本地前缀文件不存在，可按 [SynSQL 源数据记录](synsql-data.md) 重新取得固定前缀并核验摘要。

```sh
backup=training/runs/server-backup.CsRsub
CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
  .venv/bin/python -m posttrain.m5_sft_data \
  --original "$backup/data/processed/m2-1" \
  --prefix data/raw/synsql/source-prefix-v1.bin \
  --out data/processed/m5-2-rebuild
```

冻结成员顺序复算时另加 `--frozen evaluation/baselines/m5-2` 并指定新的输出目录。首次按打乱后的成员顺序复算时，一道 BIRD 参考 SQL 超时，改为按数据库路径集中复算后，另有两道 BIRD 边界查询通过重试完成（每次执行仍限 2 秒）。最终重建全部 5,815 道新增题，并按冻结成员顺序恢复原输出，`manifest.json`、`members.jsonl`、`sft.jsonl` 三份产物逐字节一致。训练加载器另行核对了本地全部 E0 底座权重摘要和 12,388 条训练记录，80 项单元测试通过。全量重新选择的边界超时可能受机型和系统负载影响，冻结成员复算用于验证原入选集合。

## 服务器训练与同卡评测入口

服务器须同步 M5-2 数据包、冻结清单与更新的训练/报告入口，并沿用已归档的 CUDA/PyTorch、Transformers、PEFT、TRL 和 SwanLab 环境。首先对扩大版数据执行已有的单卡预检，验证最长四样本、有效批量 4、参数实际更新和重载一致。若微批量 4 不满足内存条件，使用实测稳定的微批量 2 或 1，保持有效批量 4。

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
job=evaluation/results/m5-2
mkdir -p "$job"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m posttrain.m2_sft \
  --data data/processed/m5-2 --out "$job/preflight" --seed 42
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m posttrain.m2_e1 \
  --experiment M5-2 --data data/processed/m5-2 \
  --preflight "$job/preflight/report.json" --out "$job/train" --seed 42
```

正式训练从 E0 初始化 LoRA，采用 NF4 双重量化、BF16 计算、AdamW、学习率 3e−5、rank 8、alpha 16，默认一轮。按长度分批后打乱完整批次，实际监督 token 归一化，保存适配器、题序、逐步日志和 SwanLab 数据。

按 M1 协议分别生成原 E1 和扩大版 SFT 的逐题预测（同卡、同包版本、同一份冻结输入），每组评分两次。

```sh
inputs="$job/m1-inputs"
mkdir -p "$inputs"
tar -xzf evaluation/baselines/m4/m1-inputs.tar.gz -C "$inputs"
e1_adapter=evaluation/results/m2-3/train/adapter
for label in e1 expanded; do
  if [ "$label" = e1 ]; then
    run="$job/e1"
    adapter="$e1_adapter"
  else
    run="$job"
    adapter="$job/train/adapter"
  fi
  mkdir -p "$run"
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m posttrain.m1_baseline infer \
    "$inputs" "$run/generation" --adapter "$adapter"
  for phase in score rescore; do
    CUDA_VISIBLE_DEVICES='' .venv/bin/python -m posttrain.m1_baseline score \
      "$inputs" "$run/generation" "$run/$phase"
  done
done
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m posttrain.m5_sft_report \
  "$inputs" "$job/e1" "$job" "$job/comparison"
```

比较入口检查两组评测设置、权重摘要、训练题量、批次日志、逐题预测及复算差异。两集主 EX 与成本用于选定后续起点，必要时继续 SFT 的决策另按实测记录。
