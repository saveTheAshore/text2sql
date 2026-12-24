# M5 后训练增强实验报告

评测使用冻结的 Spider 开发集 1,032 题和 BIRD Train 内部开发集 512 题。所有模型沿用 M1 提示、单次贪心解码和执行评分协议。开发集用于评测和选型，训练题单与奖励回放使用训练侧数据。[冻结协议](../../evaluation/baselines/m1-1/README.md)

## 扩大 SFT 与完整题池 GRPO

| 模型 | Spider 主 EX | BIRD 主 EX | BIRD 集合 EX |
| --- | ---: | ---: | ---: |
| 原 E1 SFT（6,573 条） | 809/1,032（78.39%） | 210/512（41.02%） | 220/512（42.97%） |
| 扩大版 SFT（12,388 条） | 800/1,032（77.52%） | 211/512（41.21%） | 226/512（44.14%） |
| 完整题池标准 GRPO（1,507 题） | 817/1,032（79.17%） | 219/512（42.77%） | 229/512（44.73%） |

三组均在 RTX 4090 上评测。扩大版 SFT 在 Spider 主 EX 下降 0.87 pp，在 BIRD 主 EX 提升 0.20 pp，按两集主 EX 选原 E1 为 GRPO 起点。SFT 扩充前后，Spider 改对 29 题、退化 38 题，BIRD 改对 27 题、退化 26 题。扩大版 SFT 训练循环 97.30 分钟。[扩大版 SFT 对照](m5-sft.md)

完整题池标准 GRPO 相对原 E1 在 Spider 改对 19 题、退化 11 题，主 EX 提升 0.78 pp。BIRD 改对 13 题、退化 4 题，主 EX 与集合 EX 均提升 1.76 pp。可执行率在 Spider 提升 0.10 pp，在 BIRD 下降 0.59 pp。[完整题池运行与配对](m5-grpo.md#正式训练完成与最终模型评测)

## 训练规模与成本

| 累计训练题 | 有效组 | 有效更新 | 生成 token | 累计训练分钟 | Spider / BIRD 主 EX |
| ---: | ---: | ---: | ---: | ---: | --- |
| 256 | 67 | 46 | 44,955 | 33.44 | 未评测 |
| 512 | 143 | 96 | 97,914 | 82.77 | 未评测 |
| 768 | 211 | 145 | 148,709 | 128.39 | 未评测 |
| 1,024 | 278 | 188 | 197,894 | 168.37 | 未评测 |
| 1,280 | 343 | 235 | 251,284 | 212.01 | 未评测 |
| 1,507 | 402 | 268 | 294,550 | 246.25 | 79.17% / 42.77% |

累计时间取已提交断点的训练循环计时，末次采用完整报告的训练循环总时长。训练依次使用 RTX 4090、RTX 3090 和 RTX 4090，共约 4.10 GPU 小时，末次评测生成耗时 417.14 秒。只有末次检查点有冻结成绩，训练规模曲线展示累计训练统计，最佳阶段尚未确定。[六阶段训练规模与分卡成本](../../evaluation/baselines/m5-7/training-scale.json)

## 256 题消融与选型

| 方案 | 训练及评测 GPU | Spider 主 EX | BIRD 主 EX | BIRD 集合 EX | 有效组 / 更新 | 生成 token | 补采题 / token | 训练 GPU 小时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史标准 E2 | A5000 | 78.97% | 41.41% | 43.16% | 76 / 49 | 45,650 | 0 / 0 | 1.044 |
| 仅分层惩罚 | A30 | 79.07% | 40.62% | 42.58% | 64 / 47 | 45,216 | 0 / 0 | 0.896 |
| 仅动态补采样 | A30 | 78.97% | 40.62% | 42.38% | 72 / 28 | 45,110 | 144 / 24,341 | 0.893 |
| 历史组合 E3 | A5000 | 78.59% | 40.23% | 41.99% | 75 / 28 | 45,193 | 140 / 25,009 | 0.907 |

四组从同一 E1 出发，使用同一顺序的 256 道训练题，终点生成量最大相差 540 token。分层惩罚在 Spider 净增 1 题、BIRD 净减 4 题。动态补采样在 Spider 持平、BIRD 净减 4 题。历史同卡 E3 在 Spider 净减 4 题、BIRD 净减 6 题。单项方案与历史标准组的差值包含设备差异。等更新步数的 EX 缺少实测，表中按终点对照。M5-6 因此沿用标准 GRPO 并复用 M5-3 末次结果。[消融配置、逐题变化及复评分](grpo-ablation.md#正式结果)

## CPU 复算

在仓库根目录用项目的 Python 3.12 环境执行。命令读取已归档的预测、冻结输入和训练日志，按题目 ID 和提示摘要重建配对。它同时复核四组消融和六阶段训练统计。重新生成模型输出和执行 SQLite 评分的入口见各实验报告。

```sh
inputs="$(mktemp -d)"
work="$(mktemp -d)"
archive=evaluation/baselines
tar -xzf "$archive/m4/m1-inputs.tar.gz" -C "$inputs"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m posttrain.enhancement_report "$inputs" "$work/rebuilt"
for file in comparison.json spider_pairs.jsonl bird_pairs.jsonl; do
  cmp "$work/rebuilt/full/$file" "$archive/m5-3/comparison/$file"
done
for file in spider_pairs.jsonl bird_pairs.jsonl; do
  cmp "$work/rebuilt/sft/$file" "$archive/m5-2/comparison/$file"
done
for file in ablation.json training-scale.json; do
  cmp "$work/rebuilt/$file" "$archive/m5-7/$file"
done
```

[M4 主线报告](m4-evaluation.md) · [M5-4 语义错误分析](sql-semantic-errors.md) · [M5-7 汇总归档](../../evaluation/baselines/m5-7/)
