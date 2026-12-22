# 7B Text-to-SQL 后训练评测报告

E0 为官方 Qwen2.5-Coder-7B-Instruct，E1 为混合数据 QLoRA SFT，E2 为在同一 E1 上完成的全程 Transformers 标准 GRPO，E3 为从同一 E1 独立训练的分层惩罚与动态补采样 GRPO。四组沿用 M1 冻结题目、提示、单次贪心解码和只读执行评分。BIRD 的 512 道题来自 BIRD Train 按库切分的内部开发集。主 EX 采用项目 Spider 比较器，BIRD 集合口径单独列出。[冻结协议](../../evaluation/baselines/m1-1/freeze.json) · [E0](../../evaluation/baselines/m1-2/README.md) · [E1](m2-e1.md) · [E2](m3-e2.md) · [E3](m3-e3.md)

E1 在 RTX 4090 和 RTX A5000 上各评测一次，两次使用同一份适配器。E1−E0 使用 RTX 4090 成绩，E2−E1 和 E3−E2 使用 A5000 成绩。所有比率的分母包含评测集的全部题目。

## 评测结果

| 数据集与指标 | E0 · 4090 | E1 · 4090 | E1−E0 | E1 · A5000 | E2 · A5000 | E2−E1 | E3 · A5000 | E3−E2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spider 主 EX | 793/1,032（76.84%） | 809/1,032（78.39%） | +1.55 pp | 814/1,032（78.88%） | 815/1,032（78.97%） | +0.10 pp | 811/1,032（78.59%） | −0.39 pp |
| Spider 可执行率 | 1,004/1,032（97.29%） | 1,000/1,032（96.90%） | −0.39 pp | 1,000/1,032（96.90%） | 1,002/1,032（97.09%） | +0.19 pp | 1,002/1,032（97.09%） | 0.00 pp |
| BIRD 主 EX | 197/512（38.48%） | 210/512（41.02%） | +2.54 pp | 205/512（40.04%） | 212/512（41.41%） | +1.37 pp | 206/512（40.23%） | −1.17 pp |
| BIRD 集合口径 EX | 211/512（41.21%） | 220/512（42.97%） | +1.76 pp | 215/512（41.99%） | 221/512（43.16%） | +1.17 pp | 215/512（41.99%） | −1.17 pp |
| BIRD 可执行率 | 454/512（88.67%） | 481/512（93.95%） | +5.27 pp | 470/512（91.80%） | 472/512（92.19%） | +0.39 pp | 472/512（92.19%） | 0.00 pp |

SFT 在两集均提高主 EX。标准 GRPO 在 Spider 净增 1 题，在 BIRD 内部开发集净增 7 题。采用分层惩罚与动态补采样的 E3 每训练循环 GPU 小时获得更多有效组，两集主 EX 均下降。此次 E3 对照衡量两项改动共同作用下的结果。

表中为各运行首轮评分。A5000 上的 E1 复算时有两条 BIRD SQL 受 SQLite 2 秒边界影响，主 EX 增至 206/512（40.23%）。E2 两集逐题评分一致，复算后相比同卡 E1 的 BIRD 主 EX 净增 6 题（+1.17 pp）。E3 复算时有一条 BIRD SQL 由结果不同变为超时，可执行数降为 471/512，两集主 EX 与首轮一致。[E2 复算对照](../../evaluation/baselines/m4/e2/comparison.json) · [E3 复算对照](../../evaluation/baselines/m4/e3/comparison.json)

## 逐题得失

| 数据集 | 对照 | 改对 | 退化 | 两次均正确 | 两次均失败 | 净增正确 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spider | E1−E0 · 4090 | 65 | 49 | 744 | 174 | +16 |
| BIRD | E1−E0 · 4090 | 50 | 37 | 160 | 265 | +13 |
| Spider | E2−E1 · A5000 | 8 | 7 | 807 | 210 | +1 |
| BIRD | E2−E1 · A5000 | 10 | 3 | 202 | 297 | +7 |
| Spider | E3−E2 · A5000 | 4 | 8 | 807 | 213 | −4 |
| BIRD | E3−E2 · A5000 | 3 | 9 | 203 | 297 | −6 |

逐题归档包含原始 SQL、评分状态、所属数据库、题目 ID 和提示哈希。下方命令生成三组对照各自的 Spider、BIRD 配对明细。[E0 · 4090](../../evaluation/baselines/m1-2/score/) · [E1 · 4090](../../evaluation/baselines/m2-3/score/) · [E1 · A5000](../../evaluation/baselines/m4/e1-a5000/score/) · [E2 · A5000](../../evaluation/baselines/m4/e2/score/) · [E3 · A5000](../../evaluation/baselines/m4/e3/score/)

## 主 EX 失败分布

| 数据集 | 失败类型 | E0 · 4090 | E1 · 4090 | E1 · A5000 | E2 · A5000 | E3 · A5000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spider | 执行结果不同 | 211 | 191 | 186 | 187 | 191 |
| Spider | SQL 校验失败 | 27 | 31 | 31 | 29 | 29 |
| Spider | 执行错误 | 0 | 0 | 0 | 0 | 0 |
| Spider | 执行超时 | 1 | 0 | 0 | 0 | 0 |
| Spider | 触及结果行数上限 | 0 | 0 | 0 | 0 | 0 |
| Spider | 触及生成 token 上限 | 0 | 1 | 1 | 1 | 1 |
| Spider | 失败合计 | 239 | 223 | 218 | 217 | 221 |
| BIRD | 执行结果不同 | 249 | 261 | 255 | 255 | 257 |
| BIRD | SQL 校验失败 | 52 | 27 | 29 | 28 | 28 |
| BIRD | 执行错误 | 3 | 1 | 1 | 1 | 1 |
| BIRD | 执行超时 | 3 | 2 | 11 | 10 | 10 |
| BIRD | 触及结果行数上限 | 8 | 10 | 10 | 5 | 9 |
| BIRD | 触及生成 token 上限 | 0 | 1 | 1 | 1 | 1 |
| BIRD | 失败合计 | 315 | 302 | 307 | 300 | 306 |

执行完成但触及 10,000 行上限的预测计入可执行率，主 EX 计错。

## 实测资源

| 推理运行 | 两集生成耗时（秒） | 生成 token/秒 | 峰值保留显存（GiB） |
| --- | ---: | ---: | ---: |
| E0 · 4090 | 402.71 | 142.98 | 17.20 |
| E1 · 4090 | 393.40 | 147.54 | 17.59 |
| E1 · A5000 | 622.10 | 93.33 | 17.59 |
| E2 · A5000 | 621.06 | 92.63 | 17.59 |
| E3 · A5000 | 624.00 | 92.52 | 17.59 |

生成耗时为两集计时之和，不含权重加载。E1 在 RTX 4090 训练命令耗时 45.76 分钟，训练峰值保留 19.01 GiB。E2 在 A5000 的累计训练循环为 62.64 分钟，采样和更新阶段峰值保留分别为 11.97、9.54 GiB。E3 在 A5000 的训练循环为 54.44 分钟，采样和更新阶段峰值保留分别为 11.97、12.05 GiB。每训练循环 GPU 小时的有效组数由 E2 的 72.79 增至 E3 的 82.66，每万生成 token 的有效组数分别为 16.65 和 16.60。E3 补采消耗 25,009 个 token（55.34%）。[E1 训练记录](m2-e1.md) · [E2 训练记录](m3-e2.md#全程-transformers-正式结果) · [E3 训练记录](m3-e3.md#m3-4-训练实测)

## 模型与评测配置

底座固定为 Qwen2.5-Coder-7B-Instruct 提交 `c03e6d358207e414f1eca0bb1891e29f1db0e242`。推理使用 Transformers CUDA、BF16 和 SDPA，E1–E3 将各自 LoRA 权重合并至 BF16 底座。所有运行按输入长度排序，每批 8 题，每题贪心生成一次，最多 256 个新 token。SQL 在冻结 SQLite 快照上只读执行，每条限 2 秒与 10,000 行。BIRD 内部开发集来自 Train，本文指标对应项目固定评测集。[权重与解码配置](../../evaluation/baselines/m1-1/freeze.json) · [E1 适配器与训练配置](../../evaluation/baselines/m2-3/train/report.json) · [E2 适配器与训练配置](../../evaluation/baselines/m4/e2/train/report.json) · [E3 适配器与训练配置](../../evaluation/baselines/m4/e3/train/report.json)

## 从归档复算

服务器完成全部模型推理与 SQLite 执行评分，含 E3 的汇总在服务器两次重建一致。关机后在本地从归档独立重建汇总，并重计五份首轮及三份复算中的 12,352 条评分记录。重建汇总与服务器归档逐字节一致。三个对照均确认「改对数减退化数」等于净增正确题数。[汇总 JSON](../../evaluation/baselines/m4/summary.json) · [复算核验](../../evaluation/baselines/m4/verification.json)

安装项目 Python 3.12 环境后，从仓库根目录运行。汇总复算使用归档的逐题评分，需要 CPU 和归档输入。

```sh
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

如需重新执行 SQL，准备冻结的 SQLite 快照与底座文件。以下命令从 E2 归档生成 token 恢复并执行逐题预测，期望的 SQLite 超时波动见复算核验。其余运行可替换生成目录。原始权重和训练断点保留在服务器磁盘。[评测环境与重建步骤](../../evaluation/baselines/m1-1/README.md#复算与复现) · [原始 token 评分入口](../../posttrain/m1_baseline.py)

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.m1_baseline score \
  "$work/inputs" "$archive/e2/generation" "$work/e2-rescore"
```
