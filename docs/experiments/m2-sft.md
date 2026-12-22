# M2-2 · 单卡 7B QLoRA 验证

## 实测结果与正式配置

2026-12-21 在服务器 NVIDIA GeForce RTX 4090 单卡测试，驱动报告 49,140 MiB。PyTorch 2.7.1（CUDA 12.6）、Transformers 4.53.3、PEFT 0.16.0、bitsandbytes 0.46.1、Accelerate 1.8.1、TRL 0.20.0、SwanLab 0.10.7。[运行配置](../../evaluation/baselines/m2-2/config.json) · [原始日志](../../evaluation/baselines/m2-2/training.log)

| 微批量 | 累积次数 | 题/秒 | 输入 token/秒 | 监督 token/秒 | 峰值分配 | 峰值保留 | 预计一轮更新耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 1.91 | 1,145.82 | 63.89 | 8.41 GiB | 9.54 GiB | 57.31 分钟 |
| 2 | 2 | 2.42 | 1,451.89 | 80.95 | 11.06 GiB | 12.08 GiB | 45.23 分钟 |
| **4** | **1** | **2.70** | **1,619.40** | **90.30** | **16.51 GiB** | **19.03 GiB** | **40.55 分钟** |

三档均完成含 3,055 token 样本的 4 题长批次。峰值为 PyTorch CUDA 分配器在整档测试期间的计数，包含热身和长批次。吞吐来自 8 个相同的代表批次，输入 token 数含提示和 SQL，按非填充位置计。正式训练选微批量 4、累积 1、有效批量 4。在每题每轮使用一次的条件下，一轮有 1,644 次更新，含末尾 1 题的批次。按代表批次平均更新耗时外推，一轮更新约 0.676 GPU 小时。加上 E0 实测的 0.142 GPU 小时作为同卡全量评测参考，合计约 0.82 GPU 小时，另计模型准备、保存和重载。租赁金额按实际每 GPU 小时单价换算。[逐步耗时、梯度与显存](../../evaluation/baselines/m2-2/steps.jsonl) · [各档汇总](../../evaluation/baselines/m2-2/report.json)

## 小批过拟合与重载

| 指标 | 训练前 | 48 步后 |
| --- | ---: | ---: |
| 固定 16 题交叉熵 | 0.22172 | 0.04510 |
| 固定 16 题监督 token 准确率 | 93.30% | 98.92% |

48 步的梯度范数均有限且非零，范围为 0.08274–0.50978。20,185,088 个参数可训练，392 个 LoRA 张量全部发生变化。适配器保存后重新加载，两条固定提示返回的原始生成 token 逐条相同，16 题的监督预测摘要、损失和准确率也一致。短跑更新耗时 149.40 秒，全验证命令耗时 390.31 秒。80 项仓库测试通过。[损失、参数更新和重载记录](../../evaluation/baselines/m2-2/report.json) · [适配器配置](../../evaluation/baselines/m2-2/adapter_config.json)

适配器权重保留在服务器 `/root/text2sql/evaluation/results/m2-2/smoke/adapter`，同次运行的完整离线 SwanLab 数据保留在 `/root/text2sql/evaluation/results/m2-2/smoke/swanlab`。

## 配置与验证方法

沿用 M1 冻结的 Qwen2.5-Coder-7B-Instruct 官方提交和 M2-1 的混合 SFT 数据。使用 Transformers、bitsandbytes 和 PEFT，把 BF16 底座加载为冻结的 NF4 双重量化权重，以 BF16 计算，启用 SDPA 和非重入梯度检查点。FP32 LoRA 权重覆盖七种线性投影，秩 8、缩放参数 16、dropout 0。AdamW 学习率为 3e−5，权重衰减为 0，梯度范数上限为 1.0。[模型冻结清单](../../evaluation/baselines/m1-1/freeze.json) · [混合数据](m2-data.md) · [运行入口](../../posttrain/m2_sft.py)

微批量 1、2、4 分别累积 4、2、1 次梯度，每次有效更新均用 4 题。每个微批的损失和除以整次更新的监督 token 数，提示和填充位置不参与损失。每档从同一 LoRA 初始化和空优化器开始，先热身，再测相同的 8 组代表样本，最后更新一次含最长 4 条序列的批次。

根据代表批次的题吞吐选择微批量，重置 LoRA 后在固定的 16 道训练题上重复 12 轮。检查短跑前后的监督损失和 token 准确率、每步梯度范数和适配器参数。保存后重载同一 NF4 底座与适配器，检查短、长两个固定提示的贪心原始 token，以及 16 题在给定正确前缀时的指标和预测摘要。

## 复现

准备好冻结的底座、M2-1 训练数据和项目训练依赖。从仓库根目录执行，输出路径须为新目录。SwanLab 离线保存配置与逐步指标，原始 JSONL 同时保留。

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
  .venv/bin/python -u -m posttrain.m2_sft \
  --data data/processed/m2-1 --out training/runs/m2-2-check --seed 42
```

本次在服务器 `/root/text2sql/evaluation/results/m2-1/workspace` 执行，用 `/root/text2sql/.venv/bin/python` 和绝对数据路径 `/root/text2sql/data/processed/m2-1`，输出到 `/root/text2sql/evaluation/results/m2-2/smoke`。
