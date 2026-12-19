# PT1-2 · Spider 开发集评测协议

[实验设计](posttraining.md) · [协议实现](../../posttrain/protocol.py) · [冻结清单](../../posttrain/protocol.lock.json) · [离线检查](../../posttrain/check_protocol.py) · [配对统计](../../evaluation/paired.py)

**验收结果**　20 个开发库的 1,032 条参考 SQL 均通过了与模型输出相同的只读校验和结果比较。这里回放的是已有答案，尚未测量基座准确率。本项未对 reserve 构造提示、运行预测或执行评分。

## 复现

按[数据准备](posttraining.md#数据准备)完成转换。将 [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) 的 `488639f` 版本分词器文件放在 `models/Qwen2.5-Coder-3B-Instruct/`。本项不加载模型权重。

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m posttrain.check_protocol
.venv/bin/python -m posttrain.check_protocol --print-lock | cmp - posttrain/protocol.lock.json
.venv/bin/python -m unittest discover -s tests
```

本机 Python 3.12、SQLite 3.53.1、Transformers 4.53.3。两次生成清单逐字节一致，35 项测试通过。默认命令同时校验数据清单、协议代码、分词器、依赖版本、逐分区输入 token 摘要与回放结果。`--print-lock` 仅输出候选清单。若版本或结果漂移，先定位差异。其他 SQLite 构建可能关闭双引号字符串兼容，需要先通过完整回放。

## 输入与解码

- 只向 `make_prompt` 传入英文问题、从数据库元数据建立的 `SchemaIndex` 和分词器。系统提示固定要求生成一条只读 SQLite SELECT，只输出 SQL，字符串用单引号。用户消息依次包含 SQLite schema、问题和 SQL 提示。使用原模型聊天模板并添加生成前缀。参考 SQL、结果和开发示例均不进入输入。
- 完整展示表、字段、类型、非空约束、主键和可解析外键。优先使用完整结构。若超过 3,840 token，预留 8 token 边界余量，按问题用 BM25 选择至多 5 张表，重新计算完整聊天输入长度。禁止截断问题。仍无法容纳时报告 `input_error` 并计错。
- 评测采用 BF16，单次贪心，重复惩罚 1.0，最多新增 256 token。用 `generation_config()` 构造独立配置，避免继承模型自带的采样和重复惩罚。仅将新增 token 交给 `decode_completion`。首个 151645 或 151643 结束生成，含第 256 位。用尽上限未结束记为 `length`，不执行残缺 SQL。异常中断且未达上限须查明原因后补齐，禁止漏题。

| 分区 | 使用完整表结构 | 输入 token 最短 / 中位 / 最长 | 省略无效外键涉及的题数 |
|---|---:|---:|---:|
| sft | 5,370 / 5,370 | 136 / 330 / 2,927 | 78 |
| feedback | 1,550 / 1,550 | 163 / 438 / 1,156 | 0 |
| dev | 1,032 / 1,032 | 176 / 336.5 / 981 | 0 |

训练库 `baseball_1` 的 `fielding_postseason.team_id` 声明引用不存在的 `player.team_id`。只在提示中省略该关系，保留列、题目和源数据。长度统计不含训练目标，目标长度与掩码留待 PT2-1 核对。

## 执行与评分

1. 将原始生成文本交给 `score`，不提取代码块、不自动修复、不替换值、不删除 DISTINCT。SQLite 只读，限时 2 秒，最多 10,000 行。第 10,001 行出现即记为 `truncated`。结果被截断的 SQL 可执行，但不能得分。
2. 首次回放有 213 条被 SQLGlot 当作字段引用拦截。评测显式开启 `sqlite_quoted_values`，仅在比较运算右侧，将无表限定、与已知字段及投影别名均不匹配的双引号值视作校验树中的字符串。SQLite 执行原文。其他调用默认保持严格校验。字段、表、语句数量、只读权限和超时仍独立检查。修正后，49 条空结果和 10 条超过 1,000 行的参考均完整通过，最大结果为 2,217 行。
3. EX 为正确题数除以全部冻结成员数。只有 `correct` 得分。输入无效、生成超长、校验失败、执行异常、超时、结果截断和结果不符均计错。参考结果缺失或回放失败会终止验收。两侧均为空按 Spider 规则算一致。其他结果保留重复行，允许统一置换列。参考 SQL 文本含 `order by` 时要求行序一致，忽略大小写。
4. **口径限制**　项目在每题一个原始 SQLite 实例上评分。相同结果可能来自偶然匹配，特别是空结果。本地 EX 不能当作官方多实例 Test Suite Accuracy。

### 与上游比较器核对

核对 [Spider 官方 exec_eval.py](https://github.com/taoyds/test-suite-sql-eval/blob/master/exec_eval.py) 的 `result_eq` 和五个辅助函数。文件 SHA-256 为 `29d034db28904490c28037537a14fbb0150b6e86cef0049076c0511d6b6b77f7`。逐题把参考结果与原样、每行逆列、整表逆行、去首行四种结果配对。空表在最后一种情形增加一行 NULL。固定随机种子 42，按参考 SQL 是否含 `order by` 确定行序约束。

| 变换 | 上游判相同 | 本地判相同 | 判定分歧 |
|---|---:|---:|---:|
| 原样 | 1,032 | 1,032 | 0 |
| 逆列 | 1,032 | 1,032 | 0 |
| 逆行 | 974 | 974 | 0 |
| 改变行数 | 0 | 0 | 0 |

以上 4,128 组只验证结果比较函数。上游的 SQL 预处理、多个测试库和完整评测入口未运行。

## 配对比较

先调用 `check_settings()` 对照冻结配置。将 `load_split("dev")` 的完整成员和两组 `score` 输出交给 `paired_report`。按样本 ID 对齐，检查数据库、提示 token 哈希及状态。拒绝漏题、重复题、额外题和提示变更，包括两组同时遗漏同一题。

报告两组逐题 EX、逐库等权宏平均、各库答对数、改对、改错、两侧均对和两侧均错。主差值为候选相对基线的逐题 EX 变化，单位为百分点。按库名排序，种子 42，有放回抽取同样数量的库 10,000 次。每次保留整库配对记录及抽中次数，用当次抽中题目总数作分母，取差值分布的 2.5% 和 97.5% 分位数。只有一个库时不报告区间。

参考记录逆序自比的 95% 区间为 [0, 0]。另用 3 题和 1 题两个库构造一组改对 3 题、改错 1 题的对照，逐题 EX 净增 50 个百分点，两侧宏平均均为 50%，按库重采样区间为 [−100, 100]。这项测试用于识别误按题抽样、漏算重复库或固定分母等实现错误。
