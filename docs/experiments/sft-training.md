# PT2 · 单卡 QLoRA 训练与重载验证

[监督数据](sft-data.md) · [训练代码](../../posttrain/train_sft.py) · [训练测试](../../tests/test_train_sft.py) · [冻结评测](evaluation.md)

## PT2-2 短跑

在 NVIDIA RTX A5000 24 GB 上从原始 Qwen2.5-Coder-3B-Instruct `488639f` 初始化。旧盘仅复用核对过哈希的基座和匹配依赖，训练放在独立工作目录。无历史适配器、实验跟踪服务或外部数据。离线核验 5,352 条输入、159,458 个监督 token 和 235,483 个填充位置。短跑包含最长序列、最长目标和固定种子不放回抽取的 14 条样本。

| 项目 | 短跑实测 |
|---|---:|
| 训练样本 / 重复轮数 / 更新步数 | 16 / 12 / 48 |
| 最长序列 / 每批样本 | 3,055 / 4 |
| 每轮监督 token / 总监督 token | 747 / 8,964 |
| 同一批样本训练前后交叉熵 | 0.23817 → 0.04818 |
| 给定正确前缀时的目标 token 准确率 | 92.24% → 98.26% |
| 裁剪前梯度范数范围 | 0.184–0.721 |
| 训练用时 | 146.75 秒 |
| 峰值分配 / 预留显存 | 9.35 / 10.49 GiB |

[短跑报告](../../evaluation/baselines/pt2-2/report.json) · [逐步日志](../../evaluation/baselines/pt2-2/steps.jsonl)

48 步均有有限且非零的梯度。释放模型后重载 NF4 基座与保存的适配器，16 条样本给定正确前缀时的预测摘要一致，另对 `train_spider:004458` 检查贪心生成的完整 token 序列一致。只验证拟合与重载，不能由此推算跨库 EX。按短跑不同长度批次吞吐粗估，全量每个种子约 35–55 分钟，另计加载、校验与开发评测。

## 训练配置

- Python 3.12、PyTorch 2.7.1（CUDA 12.6）、Transformers 4.53.3、PEFT 0.16.0、bitsandbytes 0.46.1、TRL 0.20.0。驱动 550.127.05。本次训练使用 SDPA、NF4 双重量化、BF16 计算和非重入梯度检查点。
- 每层在注意力的 q、k、v、o 和 MLP 的 gate、up、down 七个投影上训练 LoRA，rank 8、alpha 16、dropout 0，共 14,966,784 个可训练参数。AdamW，恒定学习率 3e-5，无权重衰减，梯度范数上限 1.0。每批 4 题直接更新，不做梯度累积。
- 标签沿用冻结文件，右填充。对每个非屏蔽位置 t，取 t−1 的隐状态，只有这些位置经过词表投影。按整批监督 token 求平均交叉熵，包含首个 SQL token 及 EOS。CPU 测试与完整词表投影后屏蔽的损失、隐状态梯度逐项比较。训练过程无截断。
- 正式训练重新从同一原始基座创建适配器。分别使用 42、43 初始化及打乱顺序，按长度排序，每 32 题内随机组批，再打乱批次顺序。每种子一轮、1,338 步。每 300 步额外存一份适配器，仅用末步作主比较。中间适配器不包含优化器状态，不能精确断点续训。

## 复现

**使用已训练的 PT2-3 适配器时**，CUDA 生成和投影对照会校验训练脚本的哈希。请仅在独立工作副本中执行 `cp evaluation/baselines/pt2-3/train_sft.py.txt posttrain/train_sft.py`，恢复接入 SwanLab 前的训练脚本。CPU 回放归档和 SwanLab 补录可直接使用当前代码。新训练也使用当前代码，部署时请一并复制 `posttrain/swanlab_history.py`。

先在有原始数据的机器上完成[监督数据核验](sft-data.md#复现)，用 `.venv/bin/python -m posttrain.base_inputs` 导出冻结开发提示。服务器只需项目代码与清单、原始本地模型、`data/processed/sft.jsonl`、`evaluation/baselines/pt1-3/run.json` 和 `evaluation/results/pt1-3/inputs.jsonl`。最后一个文件只有输入 token、题号与哈希。使用独立工作目录，避免覆盖已有输出。

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
# 本机 CUDA Toolkit 的 libcuda.so 存根位置，仅需要时指定
export TRITON_LIBCUDA_PATH=/usr/local/cuda-12.4/targets/x86_64-linux/lib/stubs
.venv/bin/python -m posttrain.check_sft
.venv/bin/python -u -m posttrain.train_sft --smoke --out training/runs/sft-smoke
bash posttrain/run_sft.sh
bash posttrain/evaluate_sft.sh
```

[双种子脚本](../../posttrain/run_sft.sh)在短跑报告、脚本和数据哈希通过校验后串行启动训练。[评测脚本](../../posttrain/evaluate_sft.sh)使用[同一个生成入口](../../posttrain/sft_generate.py)推理基座和两个 SFT 组。两个适配器分别合并入原始 BF16 基座，三个模型用同一张卡、相同长度排序、左填充、批量 32、贪心生成上限 256。原始 MLX 基线仅供历史参照。

取回 `training/runs/sft-{42,43}/` 中的最终 adapter、report.json、steps.jsonl 和 `evaluation/results/pt2-3/`，在本地用 [CPU 评分入口](../../posttrain/sft_report.py)重放。新建归档时运行 `.venv/bin/python -m posttrain.sft_report --archive`，已有归档用 `.venv/bin/python -m posttrain.sft_report` 核验。开发集仅用于比较与诊断，不访问保留集生成结果。

## PT2-3 开发集结果

**主种子 42 的原始 EX 从 51.55% 提升到 74.32%，去掉基座完整代码围栏后仍领先 9.40 个百分点。** 种子 43 方向一致。按预先约定选 42，43 用于复验。所有成绩均为项目 Spider 开发集单实例执行分，未使用 reserve 选型，也没有启动强化学习。

[配对报告](../../evaluation/baselines/pt2-3/comparison.json) · [Base 逐题记录](../../evaluation/baselines/pt2-3/base/predictions.jsonl) · [种子 42](../../evaluation/baselines/pt2-3/sft-42/predictions.jsonl) · [种子 43](../../evaluation/baselines/pt2-3/sft-43/predictions.jsonl)

| A5000 同后端 | 原始 EX | 去围栏 EX | 可执行 | 逐库宏平均 EX | 469 对均答对 | 生成秒数 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 532/1,032（51.55%） | 670/1,032（64.92%） | 707 | 54.31% | 189 | 148.62 |
| SFT-42 | 767/1,032（74.32%） | 74.32% | 966 | 77.36% | 323 | 158.61 |
| SFT-43 | 760/1,032（73.64%） | 73.64% | 970 | 75.72% | 315 | 142.93 |

| 相对 Base 的配对变化 | 改对 / 改错 | EX 差和按库重采样 95% 区间（百分点） | 去围栏后的 EX 差和区间 |
|---|---:|---:|---:|
| SFT-42 | 274 / 39 | +22.77 [16.85, 29.35] | +9.40 [6.76, 11.82] |
| SFT-43 | 271 / 43 | +22.09 [15.58, 29.23] | +8.72 [4.85, 12.24] |

按 20 个开发库配对重采样 10,000 次，区间描述库间波动。种子 42 在 19 库净提升、1 库持平，种子 43 在 19 库净提升，real_estate_properties 少答对 1 题。两种子共同答对 716 题，只有 42 对的有 51 题，只有 43 对的有 44 题，两者均错 221 题。两次训练不能充分估计种子方差。

基座有 227 条围栏输出，按[冻结的诊断规则](research.md#基座复查)剥去完整外层围栏后增加 138 个正确答案。两个 SFT 模型都未输出围栏。诊断后基座双答对为 272 对，SFT 分别多 51 和 43 对。两组各修正了基座 173 条结果错误中的 58 条。诊断差值仍受其他格式、偶然匹配和标注误差影响。单库 EX 无法证明语义等价。

| 参考 SQL 特征 | 总题数 | Base 正确 | SFT-42 正确 | SFT-43 正确 |
|---|---:|---:|---:|---:|
| 连接 | 408 | 160 | 235 | 237 |
| 分组 | 277 | 93 | 178 | 179 |
| 子查询 | 83 | 27 | 48 | 42 |
| 集合运算 | 80 | 19 | 52 | 50 |

- **改对**　`dev:000030` 要找同时有 40 岁以上和 30 岁以下歌手的国家。基座按歌手 ID 自连接，要求同一个人满足互斥条件。两个种子都用 INTERSECT 求国家交集。
- **退化**　`dev:000139` 要按汽缸数找最大加速度。基座正确分组。两个 SFT 模型都省略 GROUP BY，SQLite 能执行，却只求出全局最大值。

### 训练成本与投影对照

每个种子监督 159,458 个 token，均完成 1,338 步，全部梯度范数有限且大于零。两份最终适配器已从服务器取回，并按训练报告中的 SHA-256 核对。权重位于本地 `training/runs/sft-42/adapter` 和 `training/runs/sft-43/adapter`，Git 忽略。服务器对应目录在 `/root/text2sql-pt2` 下。离线复核只依赖版本库中的步骤、预测、清单和本地数据及分词器。[训练时的代码快照](../../evaluation/baselines/pt2-3/train_sft.py.txt)保留原始哈希，后续入口增加了 SwanLab。

| 种子 | 含填充位置数 | 训练平均损失 | 训练秒数 | 峰值分配 GiB | 峰值预留 GiB |
|---|---:|---:|---:|---:|---:|
| 42 | 2,985,940 | 0.12496 | 2,056.14 | 9.36 | 16.26 |
| 43 | 2,976,808 | 0.12572 | 2,052.03 | 9.35 | 15.39 |

[投影对照脚本](../../posttrain/sft_projection.py) · [原始测量](../../evaluation/baselines/pt2-3/projection.json)

用种子 42 的最终适配器，按训练批次填充长度预选 P50 和 P95 各一个批次。在 A5000 上执行 `.venv/bin/python -m posttrain.sft_projection`。每种计算预热一次，交替测量四次取中位数。包括前向和反向，不执行优化器更新。显存取 PyTorch 峰值分配，不能和包含优化器状态的整轮直接比较。

| 批次 | 完整 / 监督投影位置 | 完整 / 监督峰值 GiB | 完整 / 监督秒数 | 梯度余弦相似度 |
|---|---:|---:|---:|---:|
| P50，步 357 | 1,448 / 55 | 4.85 / 2.87 | 0.998 / 0.968 | 0.999983 |
| P95，步 547 | 5,308 / 249 | 12.49 / 5.02 | 3.467 / 3.349 | 0.999981 |

两批的峰值分配分别下降 40.82%、59.81%，单步用时下降约 3.0%、3.4%。两种实现的交叉熵差均小于 1e-8，BF16 下梯度相对 L2 差分别约 0.58%、0.62%。这项实现节省了显存。两批测量不足以估算整轮加速比。

## SwanLab 展示

本次 SFT 结束后，在本机用 SwanLab 0.10.7 本地模式从已校验的训练归档重建两个实验。每个实验均有 1,338 步，逐步核对 loss、梯度范数、恒定学习率、监督和含填充位置数、单步耗时、累计耗时、峰值显存分配。开发集只有最后一步的评测值。横轴选 Step，实际训练时长见 time/elapsed_seconds。看板创建时间是导入时间，无法恢复历史 GPU 利用率、功耗或温度。没有上传云端。

看板目录 `training/runs/swanlab-pt2-3` 在 Git 忽略范围内。当前机器已有日志与隔离的看板组件，重新打开只需下方最后一条命令。新副本先装好训练依赖，按顺序运行。导入命令拒绝覆盖已有目录。

```sh
uv pip install --target .venv/dashboard --python .venv/bin/python 'swanboard==0.1.10b2'
PYTHONPATH=.venv/dashboard .venv/bin/python -m posttrain.swanlab_history
PYTHONPATH=.venv/dashboard .venv/bin/swanlab watch training/runs/swanlab-pt2-3 --host 127.0.0.1 --port 5092
```

[补录入口](../../posttrain/swanlab_history.py)也支持 `--mode offline --out 新目录` 生成可后续同步的离线记录。今后的 SFT 训练默认在训练进程内用 SwanLab offline 逐步记录并保留 JSONL。安装看板组件后可指定 `--swanlab-mode local`。在线模式只在明确指定时使用。训练后单独评分的开发集指标由补录入口合并。
