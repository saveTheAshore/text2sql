# PT2-1 · Spider 监督微调数据

[构建脚本](../../posttrain/sft_data.py) · [训练清单](../../posttrain/sft.lock.json) · [批次检查](../../posttrain/check_sft.py) · [单元测试](../../tests/test_sft_data.py) · [输入与评测协议](evaluation.md)

从 5,370 道冻结的 sft 候选中保留 **5,352 道（99.66%）**，覆盖全部 112 个数据库。按库统计有 3,074 个不同的训练 SQL 文本，用 [sql_key](../../posttrain/spider.py) 规范化后有 3,073 个目标。保留同一 SQL 的不同问法。没有因长度丢弃或截断样本。构建、回放与组批检查只使用 CPU，不加载模型权重。

## 复现

准备好 [Spider 数据](posttraining.md#数据准备) 和 [Qwen 分词器](evaluation.md#复现)，从仓库根目录运行。训练依赖用于验证实际 TRL 组批行为。

```sh
uv sync --locked --python 3.12 --group training
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m posttrain.sft_data
.venv/bin/python -m posttrain.sft_data --check
.venv/bin/python -m posttrain.check_sft
.venv/bin/python -m unittest discover -s tests
```

默认命令在临时目录构建，清单一致后发布到 `data/processed/sft.jsonl`（约 28 MiB，Git 忽略）。`--check` 重新构建并核对本地文件，不覆盖已有数据。`--print-lock` 仅打印候选清单。两次独立构建结果一致，SHA-256 为 `84288277e4727b11726ebdc7f161f757ada0635ea3adc213e9af66a358a0ba5e`。

## 样本筛选

- 只使用 `load_split("sft")`。在筛选前对 5,370 题按原顺序重算输入 token 摘要，必须与 PT1-2 清单相同。输入只含英文问题、Schema 和统一聊天指令。独立检查了输出顺序、题号和库名，未出现 feedback、dev 或 reserve 成员。
- 采用 SQLGlot 27 的 SQLite 方言输出单条只读查询，去掉注释、末尾分号。使用评测协议的双引号规则区分字符串和标识符，986 条入选样本将双引号值改写为单引号。所有目标均通过 SQL 格式检查。
- **排除 17 条语法树往返不一致的记录。** 这些题的原始 SQL 包含没有直接连接条件的 JOIN，格式化后出现逗号连接。例如 `train_spider:003131` 问出访最多的工程师，原 SQL 未指定工程师与访问记录的连接条件。部分其他查询在后续 JOIN 中补充了条件。统一按保守规则剔除，不能推断这 17 条都存在语义错误。
- **排除 1 条控制字符记录。** `train_spider:005635` 的 Australia 值末尾含制表符。避免擅自改变字面量，整题排除。全部排除题号见训练清单，原始分区未修改。
- 每个入选目标都在锁定的 SQLite 上执行，按 PT1-2 原始参考结果比较，5,352 条全部一致。校验失败、执行失败、超时、截断或不匹配会阻止发布。保留 137 道参考为空的题，单库结果相同无法保证自然语言和 SQL 语义完全一致。

## 训练标签与长度

JSONL 每行包含 `sample_id`、`db_id`、`prompt_sha256`、`sql`、`input_ids` 和 `labels`。训练使用 `posttrain.sft_data.training_rows()`，先验证协议和文件哈希，只向训练器返回后两个字段。直接使用已有 token 与标签，避免重新套模板、再次追加 EOS 或覆盖 labels。

使用完整对话模板编码后，核对助手答案开始前的 token 与评测提示逐个一致。模板末尾在 `<|im_end|>` 后还有换行，仅移除这个换行。系统消息、用户消息及助手角色前缀的标签全部为 −100，SQL 第一个 token 至结束标记 151645 的标签等于对应输入 token。标签不预移位，由因果语言模型内部完成移位。

| 范围 | 最短 | P50 | P95 | 最长 | token 合计 |
|---|---:|---:|---:|---:|---:|
| 提示 | 136 | 329 | 1,277 | 2,927 | 2,789,739 |
| 助手 SQL 与结束标记 | 5 | 22 | 67 | 182 | 159,458 |
| 整条序列 | 143 | 361 | 1,326 | 3,055 | 2,949,197 |

提示上限 3,840，目标含 EOS 上限 256，总上限 4,096。合计 175 条超过 1,536，78 条超过 2,048。PT2-2 预检需覆盖最长 3,055 token 样本，禁止使用更短的默认截断长度。参与损失的 token 占非填充输入的 5.41%。

在 CPU 上用 TRL 0.20.0 的 `DataCollatorForLanguageModeling` 按文件顺序每批 8 条右填充，仅验证数据。单独编码 SQL 并追加 EOS，反推出提示边界，逐个核对输入指纹、标签和注意力掩码。5,352 条均通过，159,458 个目标 token 参与监督，235,483 个填充位置的标签均为 −100 且注意力掩码为 0。批量 8 只用于检查。

## R0-2 后的复核

重新执行上方的 `--check`、组批检查和全仓测试。重建文件与冻结清单的哈希一致，52 项测试通过。新增检查复用已验证的提示指纹，若发现重复提示或整条标签均被屏蔽就报错。5,352 个提示均不同。原文与规范化目标数相差 1，来自 `train_spider:005312`、`005313` 和 `005342`、`005343` 两组 SQL 的标识符大小写差异。未改动训练文本。

**模拟右截断到 2,048 token 会使 78 条长样本全部失去监督信号。** 这 78 条的提示长度均至少为 2,896，合计会丢失 3,186 个目标 token（含 EOS）。`check_sft` 只统计模拟损失，不截断真实数据。最长序列为 `train_spider:003698`，提示 2,921 加目标 134，共 3,055 token。最长目标为 `train_spider:003293`，含 EOS 共 182 token。两条样本可分别用于 PT2-2 的输入长度和答案边界检查。
