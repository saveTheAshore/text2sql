# M2-1 · 7B 混合 SFT 数据与 GRPO 题池

## 冻结题单

| 题池 | 来源 | 基础 | 中间 | 复杂 | 合计 |
| --- | --- | ---: | ---: | ---: | ---: |
| GRPO | Spider feedback | 160 | 280 | 160 | 600 |
| GRPO | BIRD Train | 96 | 320 | 184 | 600 |
| GRPO | SynSQL | 40 | 46 | 222 | 308 |
| **GRPO** | **全部** | **296** | **646** | **566** | **1,508** |
| SFT | Spider SFT | 1,250 | 1,750 | 1,000 | 4,000 |
| SFT | BIRD Train | 200 | 1,000 | 600 | 1,800 |
| SFT | SynSQL | 95 | 150 | 528 | 773 |
| **SFT** | **全部** | **1,545** | **2,900** | **2,128** | **6,573** |

GRPO 覆盖 72 个库，SFT 覆盖 180 个库。两池的样本 ID、规范化问句和同快照规范化 SQL 的交集均为 0。BIRD 的 600 道 GRPO 成员在 SFT 抽取前移除。SynSQL 剔除 37 条 SQL 加 EOS 超过 256 token 的候选（GRPO 12、SFT 25），另剔除 2 条单查询结构校验未通过的 SFT 候选。配额、实际分布、各项剔除数量、快照及产物摘要均在清单中。[冻结清单](../../evaluation/baselines/m2-1/manifest.json) · [逐题成员](../../evaluation/baselines/m2-1/members.jsonl)

| SFT token 范围 | P50 | P95 | 最长 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 提示 | 411 | 1,344 | 2,927 | 3,908,250 |
| SQL 与 EOS | 35 | 107 | 253 | 274,676 |
| 完整序列 | 467 | 1,437 | 3,055 | 4,182,926 |

服务器 CPU 核验 228 个候选快照。首次构建耗时 175.84 秒，按冻结成员再回放耗时 163.24 秒，两个 JSONL、成员索引和清单逐字节一致。独立读回 6,573 条训练记录，监督掩码、EOS 和 SQL 解码逐条通过。仓库 80 项测试通过。服务端完整数据位于 `/root/text2sql/data/processed/m2-1`，其中 `sft.jsonl` 为 47,398,202 字节，`grpo.jsonl` 为 17,756,979 字节。[服务器构建及复算日志](../../evaluation/baselines/m2-1/build.log)

## 来源与分库

Spider 复用冻结的 SFT 分区及已通过监督回放的 5,352 题，GRPO 从 Spider feedback 分区取题。BIRD 两池只从 BIRD Train 的训练分区取题，使用其中快照不超过 300 MiB 的 24 个库、共 3,093 道候选。四个超限库的 735 题因服务器快照传输成本排除。BIRD 的开发、诊断、预检留出及 Mini-Dev 和 Spider 的开发、reserve 库均受保护。SynSQL 沿用已按库分开的候选子集，核验 Apache-2.0 许可、固定提交、题单和 SQLite 快照摘要。[Spider 历史监督数据](sft-data.md) · [BIRD 分库](difficulty.md#r1--数据与奖励预检) · [SynSQL 来源与构建](synsql-data.md)

复用项目的 SQL 结构三层。集合运算、嵌套 SELECT、HAVING 或至少两次 JOIN 归复杂层。剩余题里，一次 JOIN、分组或聚合归中间层，其余为基础层。SynSQL 原始四档标签保留在逐题来源字段中。

固定种子 42。每池、每来源、每层分别按库轮转，库序和库内题序独立固定。先按层配额取题，某层候选耗尽时从同来源其他层轮转补足。预留 GRPO 后核对 SFT 的样本 ID、规范化问句和同快照规范化 SQL，SQL 比对同时覆盖原始参考与规范化监督目标。SFT 保留同一目标的不同问法。两池完成后分别打乱最终保存顺序。[构建入口](../../posttrain/m2_data.py)

隔离检查发现 Spider 训练库 `spider/formula_1` 与 BIRD Mini-Dev 的 `bird/formula_1` 库名相同。Mini-Dev 缺少可比较的数据库文件，本次混合题单排除该库的 79 道候选，Spider 原有分库保持不变。

## 回放与标签

用冻结 SQLite 快照按 2 秒和 10,000 行上限回放参考和监督目标。出现边界超时时重试一次，复算沿用归档成员。Spider 和 SynSQL 参考须匹配已有归档。BIRD Train 训练侧首次执行结果写入 GRPO 记录或以摘要写入 SFT 记录，规范化 SQL 须通过项目 Spider 比较器及 BIRD 集合比较器。参考、目标、快照和题单均有摘要。

使用 M1 锁定的 7B 分词器和问题与 Schema 聊天模板，输入上限 3,840 token，监督目标含 EOS 上限 256 token。系统、用户和助手前缀标签均为 −100，SQL 与结束符 151645 的标签等于对应输入 token。目标长度超限时剔除整题。监督内容只取 SQLite SQL 和 EOS，源数据的证据、解释与思维链不进聊天记录。GRPO JSONL 保存提示 token，并单独保存参考 SQL、结果和执行所需数据库描述。

## 复算命令

从仓库根目录执行。需要 M1 的官方 7B 分词器、Spider 转换和历史 SFT 文件、BIRD 冻结分区与训练快照，以及经校验的 SynSQL 候选子集。全流程使用 CPU。

```sh
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false
.venv/bin/python -u -m posttrain.m2_data data/processed/m2-1-rebuild \
  --frozen evaluation/baselines/m2-1
cmp data/processed/m2-1-rebuild/manifest.json evaluation/baselines/m2-1/manifest.json
cmp data/processed/m2-1-rebuild/members.jsonl evaluation/baselines/m2-1/members.jsonl
```

复算入口会校验输出数据的摘要与归档清单一致。首次选择候选时省去 `--frozen` 并使用新输出目录。训练可以用 `posttrain.m2_data.training_rows(folder)` 读取数据目录中已构造的 `input_ids` 和 `labels`，默认目录为仓库下的 `data/processed/m2-1`。从服务器本次隔离工作目录调用时，传入上述服务端数据的绝对路径。

服务器上已经校验的训练快照位于 `/root/text2sql/data/raw/bird/train/databases`，分区数据及构建入口在本次运行的工作目录中。可直接在服务器复算。

```sh
cd /root/text2sql/evaluation/results/m2-1/workspace
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
  /root/text2sql/.venv/bin/python -u -m posttrain.m2_data \
  /root/text2sql/evaluation/results/m2-1/rebuild \
  --frozen /root/text2sql/data/processed/m2-1
```
