# PT1-3 · 原始 Qwen2.5-Coder-3B-Instruct 开发基线

[评测协议](evaluation.md) · [逐题预测](../../evaluation/baselines/pt1-3/predictions.jsonl) · [分组报告](../../evaluation/baselines/pt1-3/report.json) · [运行记录](../../evaluation/baselines/pt1-3/run.json) · [原始生成 token](../../evaluation/baselines/pt1-3/tokens.jsonl)

## 开发集结果

**534 / 1,032 题执行正确，EX 为 51.74%。** 20 个数据库等权平均 EX 为 54.10%。710 条 SQL 可执行（68.80%），包括 1 条结果超限的查询。成绩采用本项目单库执行协议，旧版固定测试使用不同题集和输入配置，两个分数不能直接相减来判断能力变化。

| 互斥状态 | 数量 | 解释 |
|---|---:|---|
| 正确 | 534 | 其中 36 条参考结果为空 |
| 校验失败 | 321 | 224 条含 Markdown 代码围栏，另有 97 条未含围栏 |
| 执行结果不同 | 175 | SQL 可执行，返回结果与参考不符 |
| 执行异常 | 1 | `dev:000228` 在非聚合查询中按 COUNT 排序 |
| 返回行数超限 | 1 | `dev:000458` 多连接了排名表，返回超过 10,000 行 |
| 输入超限、生成超长、超时 | 0 | 所有生成均遇到结束标记 |

### 错误分布与归因

| 参考 SQL 特征 | 正确 / 总题数 | EX | 含代码围栏 |
|---|---:|---:|---:|
| 聚合 | 279 / 551 | 50.64% | 146 |
| 连接 | 156 / 408 | 38.24% | 117 |
| 分组 | 92 / 277 | 33.21% | 127 |
| 排序 | 117 / 235 | 49.79% | 52 |
| 子查询 | 27 / 83 | 32.53% | 16 |
| 集合运算 | 18 / 80 | 22.50% | 30 |

标签取参考 SQL 的 SQLGlot 节点，允许重叠。子查询按 `exp.Subquery` 节点统计。空参考题为 36/49，非空参考题为 498/983。单库空结果存在偶然匹配的可能。

- **格式。** `dev:000002` 输出的查询外包了 Markdown 代码围栏，直接校验失败。相邻同义题 `dev:000003` 直接输出 SQL 并答对。不能据此认为所有带围栏的答案内部 SQL 都正确。保持原始输出评分，不额外计分。
- **表和字段。** `dev:000006` 查询最年轻歌手的歌曲名和发行年份。两个字段就在 singer 表，模型却连接了不存在的 song 表。
- **集合条件。** `dev:000030` 要找同时有 40 岁以上和 30 岁以下歌手的国家。模型按歌手 ID 自连接，让同一个人同时满足两个互斥年龄条件。参考查询对两个国家集合取交集。
- **聚合顺序。** `dev:000044` 要统计容量最大场馆的演唱会数量。模型先对全部连接结果计数再排序，丢失了场馆限制。

后续监督微调需区分格式服从与 SQL 推理的贡献。除主指标外，可用基座固定的 224 条带围栏题和 175 条结果不同题分别报告改对数，再检查原本正确的 534 题有多少退化。按基座输出固定分组，避免每轮换分母。

### 本机成本与复核

Apple M5、16 GiB 统一内存。最长 16 条预检耗时 17.74 秒，MLX 峰值 7.24 GiB。正式运行重新生成全部题目，预检与全量对应的 16 条生成 token 一致。正式运行加载模型 0.57 秒，生成 368.75 秒，含预填充和批调度，MLX 峰值 8.61 GiB。工作进程计时 371.50 秒，含模型哈希检查和加载，不含依赖导入、准备输入和 SQL 评分。

共输入 406,288 token，输出 35,927 token（含结束标记）。生成长度中位数 32.5，P95 为 71，最大 150。全程批量吞吐 2.80 题/秒、97.43 输出 token/秒，不能作为单请求交互时延。

归档后重新解码和评分，1,032 条预测文本及状态均一致，汇总与归档一致。这是同一次模型生成的确定性重放。全仓 38 项单元测试通过。

## 运行与核验

本次只使用冻结的 Spider dev 分区。原模型提交 `488639f1ff808d1d3d0ba301aef8c11461451ec5`，两个原始 safetensors 分片，未加载适配器。模型配置和分片 SHA-256 见运行记录。所有模型参数均为 BF16。按 PT1-2 评测协议保留原始输出，单次贪心生成，最多新增 256 个 token。未提取代码块、修复 SQL 或使用工具重试。

- [输入准备](../../posttrain/base_inputs.py)使用项目锁定的 Transformers 4.53.3 和原始聊天模板。重算全部开发题的有序 token 摘要，与冻结清单对照。仅传递样本 ID、输入 token 和哈希。
- [生成进程](../../posttrain/base_mlx.py)使用 MLX 0.32.5、mlx-lm 0.28.3，单独加载原始权重。该进程的 Transformers 5.27.1 不参与分词或解码。按长度调度，每次预填充 8 条，同时解码最多 48 条。左填充由批量缓存屏蔽。直接取最后一位 logits 的 argmax，遇到 151645 或 151643 即停。
- [评分与归档](../../posttrain/base_report.py)回到项目环境，检查冻结输入、模型身份、生成脚本、题号、样本数、停止原因及文件哈希。按原分区顺序恢复文本，调用冻结的 `decode_completion` 和 `score`。仅在评分阶段使用参考信息进行比较和分类。
- `predictions.jsonl` 每行保留题号、库名、提示哈希、模型原文、停止原因、状态、长度和分析标签。问题与参考 SQL 可通过 `load_split("dev")` 按 `sample_id` 关联。与后续模型的配对比较使用完整成员和相同提示哈希。

## 在本地复核

按[数据准备](posttraining.md#数据准备)准备 Spider 以及[冻结分词器](evaluation.md#复现)。以下命令只需 CPU，不依赖原始模型权重或 MLX。默认从归档中的原始生成 token 重新解码、执行和计分，对照逐题文件和汇总。

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m posttrain.base_report
.venv/bin/python -m unittest discover -s tests
```

### 在 Apple Silicon 上重新生成

生成进程会新建 `evaluation/results/pt1-3/base/`。已有本地运行时，先在独立工作副本复现。将原始模型放在 `models/Qwen2.5-Coder-3B-Instruct/`。在独立目录安装 MLX 依赖，避免改变项目分词器。仅在生成进程传入该目录。

```sh
uv pip install --python .venv/bin/python --target .venv/mlx-base \
  'mlx==0.32.5' 'mlx-lm==0.28.3' 'transformers==5.27.1'
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
.venv/bin/python -m posttrain.base_inputs
PYTHONPATH=.venv/mlx-base .venv/bin/python -m posttrain.base_mlx --smoke
PYTHONPATH=.venv/mlx-base .venv/bin/python -m posttrain.base_mlx
.venv/bin/python -m posttrain.base_report --compare
```

`--smoke` 只运行最长的 16 道题，结果不混入正式记录。生成工作目录和预检目录均禁止覆盖。初次封存命令为 `.venv/bin/python -m posttrain.base_report --archive`，现有归档已创建，复现使用 `--compare` 即可。不同批大小、批次组成、硬件与后端可能令 BF16 贪心输出发生变化。后续权重对照应保持相同后端和调度参数，若更换须重测对照。
