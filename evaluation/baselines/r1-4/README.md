# R1-4 · BIRD 诊断候选与固定预算回放

[R1 实验方案](../../../docs/experiments/difficulty.md) · [GPU 采样入口](../../../posttrain/r1_bird_sample.py) · [CPU 评分入口](../../../posttrain/r1_bird_score.py)

使用 RTX 3090 上的 SFT-42。CUDA 12.6、BF16、SDPA，每批 8 道题，每题 6 条，温度 1、top-p 1、top-k 0，最多新增 256 token。候选顺序跟随冻结的 128 道诊断题，每批采样种子为 42 加批次序号。实际生成 37,216 token，用时 233.14 秒，峰值分配显存 11.03 GiB。

| 统计项 | 结果 |
|---|---:|
| 固定组正奖励候选 | 98/512 |
| 固定组可执行候选 | 327/512 |
| 固定组混合题 | 24/128 |
| 固定组全对 / 全错 | 13 / 91 |
| 六条候选混合题 | 28/128 |
| 首两条都是可执行错误且结果不同 | 18/128 |
| 正优势 / 负优势条目 | 46 / 50 |

BIRD 集合比较器与主分析的 Spider 比较器在固定组 9 条、全部候选 12 条上判分不同。主奖励沿用冻结的 Spider 比较器。

**评分位置说明。** GPU 运行完成后，自动审批拒绝了向 3090 上传诊断记录和 SQLite 快照的请求。理由是评测数据传输尚未获得专门授权。为保留用户本次指令和完成实验，原始 token 候选已取回本机，在同一执行预算下做 CPU 评分。复评中四条候选由超时变为可执行的错误结果，但其零奖励不变。768 条奖励、100 次分配封存和固定组优势均复核一致。

生成提示 token、在 CUDA 3090 采样后，把原始候选复制到拥有冻结 BIRD 数据的工作机，再运行 CPU 评分和采样回放。

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m posttrain.r1_bird_sample --export evaluation/results/r1-4-inputs
.venv/bin/python -B -m posttrain.r1_bird_score evaluation/results/r1-4/raw-3090 --out evaluation/baselines/r1-4
```

候选输出目录包含原始 token、3090 运行清单、逐条 SQL 和奖励、100 次分配封存、固定组优势、汇总报告以及提示 token 输入。文件哈希列在同目录的 `manifest.json`。
