# SynSQL 训练候选子集

数据来自 Apache-2.0 许可的 SynSQL-2.5M，提交为 `cca2c84cc3b41afa6b51534762a6a3a4a420baca`。以官方 `data.json` 前 32 MiB 中的 10,076 条完整记录作为候选范围，并核验官方 SQLite 压缩包的 SHA-256。这个范围用于准备少量训练样本，覆盖范围由文件前缀决定。[数据卡](https://huggingface.co/datasets/seeklhy/SynSQL-2.5M/tree/cca2c84cc3b41afa6b51534762a6a3a4a420baca)

| 题池 | 题数 | SQLite 库 | 各难度题数 |
| --- | ---: | ---: | --- |
| SFT 候选 | 800 | 45 | Simple、Moderate、Complex、Highly Complex 各 200 |
| GRPO 候选 | 320 | 20 | 四档各 80 |

以种子 42 按数据库分池，再在各难度内跨库轮流取样。依据项目 SQLite 只读执行限制筛选参考 SQL，剔除依赖当前时间等运行状态的查询，输出时移除思维链。使用现有 Spider、BIRD 和 BIRD Train 分区检查库名、数据库摘要和规范化问句，另核对两池的样本 ID 和同库规范化 SQL。1,120 条参考在本地再次执行后与归档结果逐条一致。

本地目录为 `data/raw/synsql/subset-v1`，服务器目录为 `/root/text2sql/data/raw/synsql/subset-v1`。服务器校验通过的 68 个文件包括 65 个 SQLite 快照、两个 JSONL 题单和 `manifest.json`。正式混合比例、7B 分词后长度及监督掩码留在 M2-1 验收。

## 复算与校验

在仓库根目录、已有 Spider 和 BIRD 处理产物的工作副本执行。构建脚本会核对数据库压缩包和拼接后前缀的摘要，并拒绝覆盖已有子集目录。[构建脚本](../../data/synsql_subset.py)

```sh
synsql_source_dir="$(mktemp -d)"
synsql_url='https://huggingface.co/datasets/seeklhy/SynSQL-2.5M/resolve/cca2c84cc3b41afa6b51534762a6a3a4a420baca'
curl -fsSL "$synsql_url/databases.zip" -o "$synsql_source_dir/databases.zip"
curl -fsSL --range 0-16777215 --max-filesize 16777216 "$synsql_url/data.json" -o "$synsql_source_dir/first.json"
curl -fsSL --range 16777216-33554431 --max-filesize 16777216 "$synsql_url/data.json?download=true" -o "$synsql_source_dir/second.json"
.venv/bin/python -m data.synsql_subset "$synsql_source_dir/databases.zip" "$synsql_source_dir/first.json" "$synsql_source_dir/second.json"
```

在 Linux 服务器的子集目录执行 `sha256sum -c SHA256SUMS`。在 macOS 使用 `shasum -a 256 -c SHA256SUMS`。
