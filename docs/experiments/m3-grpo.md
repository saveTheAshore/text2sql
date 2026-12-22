# M3-1 · 标准 GRPO 短跑与温度选择

## 对照结果

| 指标 | 温度 1.0 | 温度 1.1 |
| --- | ---: | ---: |
| 生成候选 / token | 256 / 10,712 | 256 / 11,085 |
| 原始正奖候选 | 168 | 156 |
| 有效混合组 | 23/64（35.94%） | 20/64（31.25%） |
| 全对 / 全错 / 争议组 | 29 / 10 / 2 | 26 / 16 / 2 |
| 有效更新 | 15/16 | 12/16 |
| 有效混合组 / 万生成 token | **21.47** | 18.04 |
| 正优势槽位 / 万生成 token | 42.01 | 41.50 |
| 生成 token/秒 | 23.97 | 23.63 |
| 峰值保留显存，生成 / 更新 | 11.99 / 11.64 GiB | 11.99 / 9.54 GiB |
| 训练循环秒数 / 有效更新 | 32.87 | 42.22 |
| 命令墙钟时间（含加载和重载） | 705.90 秒 | 703.54 秒 |

**E2 和可选 E3 统一使用温度 1.0。** 两档均超过 10 次有效更新，因此按每万生成 token 的有效混合组数选型。两档各有 392 个 LoRA 张量发生变化，梯度均有限且非零，重载后最短与最长两题的贪心 token 均一致。两档训练循环耗时分别为 493.06 和 506.67 秒。服务器复算了组内优势、有效更新和温度对照。[对照汇总](../../evaluation/baselines/m3-1/comparison/comparison.json) · [1.0 报告](../../evaluation/baselines/m3-1/t1.0/report.json) · [1.1 报告](../../evaluation/baselines/m3-1/t1.1/report.json)

## 奖励复核

R2-2 的 14 条正确对照、28 条语义反例和 8 条边界候选通过区分库回归检查，正确对照全部获奖，反例和边界候选均获零奖。正式训练使用原 SQLite 快照上的二值奖励和整组筛选。[R2-2 回放](../../evaluation/baselines/m3-1/t1.0/r2-2.json)

诊断短跑发现同一道 SynSQL 题的空结果可让遗漏点赞数据或错误分组的 SQL 获得正优势。最终规则整体排除有正奖的空结果组，两档各排除两组，其中一组包含与空表参考完全一致的候选。首次运行还发现 TRL 的 PEFT 初始化重新启用了默认梯度检查点，首批反传因缺少计算图而中止。正式两档均沿用非重入配置，从同一 E1 重新启动。[空结果历史候选与优势复验](../../evaluation/baselines/m3-1/empty-regression.json)

复查 25 个正奖槽位，其中 13 个曾获正优势。19 个符合问题及参考，2 个依赖当前快照中的去重条件，2 个正确空结果被保守排除。余下两个槽位分别来自两档的同一道 SynSQL `json_index:8903`。题目要求所有用户，参考和候选均漏掉 1 个没有访问记录的用户。E2、E3 选题须排除该题。按已有日志剔除该组后，1.0、1.1 分别余 14、12 个有信号的批次和每万 token 20.93、17.46 个有效组。未发现同库跨题复用相同正奖 SQL。[逐候选审计](../../evaluation/baselines/m3-1/comparison/judgments.jsonl) · [错误参考及扣除复算](../../evaluation/baselines/m3-1/comparison/audit.json)

每档保存参考 SQL、原始候选 token、执行状态、二值奖励、筛选标记和优势。适配器权重保留在服务器运行目录下的 `t1.0/adapter` 与 `t1.1/adapter`。[1.0 轨迹](../../evaluation/baselines/m3-1/t1.0/groups.jsonl) · [1.1 轨迹](../../evaluation/baselines/m3-1/t1.1/groups.jsonl) · [1.0 训练日志](../../evaluation/baselines/m3-1/temperature-1.0.log) · [1.1 训练日志](../../evaluation/baselines/m3-1/temperature-1.1.log)

## 运行协议

两档从同一 E1 适配器加载可训练 LoRA，用同一官方 7B 底座和 NF4/BF16 配置。种子 42，从 M2-1 的预留池按来源与三档难度固定取 64 题，其中 Spider 28、BIRD Train 24、SynSQL 12。两档成员及顺序相同。每批 4 题，每题在线独立采样 4 条 SQL，最多 256 个新 token，top-p 1.0，关闭 top-k。两档各用温度 1.0 或 1.1。[E1 起点](m2-e1.md) · [M2-1 预留池](m2-data.md) · [训练入口](../../posttrain/m3_grpo.py)

先回放每题冻结参考，随后用 M1 的只读执行器和 Spider 比较器对完整候选给二值奖。格式、校验、执行、超时、截断和结果不符均给 0。参考不可用时整题跳过。若正奖候选使用运行状态，或与数据相关的参考被无表查询或完全不同表的查询匹配，则暂判争议并屏蔽整组。空结果匹配保留原始二值奖，整组不参与优势或更新。其余全对或全错组也跳过，混合组按样本标准差加 0.0001 计算优势。

筛选后用 TRL 0.20.0 `GRPOTrainer.compute_loss` 计算标准 GRPO 损失，每份轨迹只更新一次，KL 系数为 0。每次反传最多两条完成序列，按有效候选序列数加权累积。若一个固定批没有混合组，跳过优化器更新。AdamW 学习率 5e−6，梯度范数上限 1.0。所有在线采样均在更新前由当前策略完成。

候选与组内优势保存为逐题 JSONL，更新记录保留实际梯度范数及生成、奖励和更新耗时。每档结尾保存适配器并重载，比较最短和最长固定提示的贪心 token，单独记录真实参数变化。配置与逐步指标另写入离线 SwanLab。

## 复现

准备好 M2-1 数据、E1 最终适配器和服务器训练环境。输出目录须为新目录。以下命令在仓库根目录执行。

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
grpo_data=data/processed/m2-1
e1_train=evaluation/results/m2-3/train
grpo_run=evaluation/results/m3-1-rebuild
CUDA_VISIBLE_DEVICES='' .venv/bin/python -u -m posttrain.m3_grpo \
  --data "$grpo_data" --e1 "$e1_train" --out "$grpo_run/preflight" --seed 42 --preflight-only
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m posttrain.m3_grpo \
  --data "$grpo_data" --e1 "$e1_train" --out "$grpo_run/t10" --seed 42 --temperature 1.0
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m posttrain.m3_grpo \
  --data "$grpo_data" --e1 "$e1_train" --out "$grpo_run/t11" --seed 42 --temperature 1.1
CUDA_VISIBLE_DEVICES='' .venv/bin/python -u -m posttrain.m3_grpo_report \
  "$grpo_run/t10" "$grpo_run/t11" "$grpo_run/comparison"
```

服务器正式对照运行目录为 `/root/text2sql/evaluation/results/m3-1-final`，工作目录为 `/root/text2sql/evaluation/results/m2-1/workspace`。在服务器运行时使用绝对的项目 Python、数据和适配器路径。

可从本仓库的两档归档直接复算温度对照与抽样清单。

```sh
.venv/bin/python -u -m posttrain.m3_grpo_report \
  evaluation/baselines/m3-1/t1.0 evaluation/baselines/m3-1/t1.1 \
  evaluation/results/m3-1-recompute
```
