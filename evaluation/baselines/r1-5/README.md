# R1-5 · 混合 SFT 触发判定

R1-5 沿用 PT2-3 的 SFT-42 作为唯一起点。冻结规则要求两个条件同时成立，才启动混合 SFT 和等步数 Spider 续训对照。诊断集满足全错题数条件，混合题数条件未触发。[冻结规则](../../../docs/experiments/difficulty.md) · [机器可读决策](decision.json)

| 冻结条件 | R1-4 逐题重算 | 判定 |
|---|---:|---|
| 六条候选均为零奖励的题至少 64/128 道 | 89/128 | 达到 |
| 前四条同时出现正奖励和零奖励的题少于 16 道 | 24/128，覆盖 12 个库 | 未达到 |

按 R1-3 冻结顺序核对 128 道题、768 条候选、批次种子及原始 token 长度。逐条主奖励与评分状态一致，前四条奖励与固定组优势归档一致。复核 R1-4 文件哈希，以及本地适配器权重与 PT2-3 和 R1-4 的型号及哈希。决策使用统一的 Spider 比较器，候选奖励的语义可靠性留待 R1-6 盲审。跳过两组共 256 步续训和 1,536 条诊断候选重采样，生成预算上限为 393,216 个新增 token。[R1-4 归档](../r1-4/README.md)

在仓库根目录运行以下命令，可用现有归档重算触发条件与核验起点，无需模型推理。

```sh
.venv/bin/python -B - <<'PY'
from collections import defaultdict
import json
from pathlib import Path

from data.convert_datasets import sha256_file

archive = Path("evaluation/baselines/r1-4")
manifest = json.loads((archive / "manifest.json").read_text())
assert all(sha256_file(archive / name) == digest for name, digest in manifest.items())
decision = json.loads(Path("evaluation/baselines/r1-5/decision.json").read_text())
assert sha256_file(archive / "manifest.json") == decision["source"]["r1_4_manifest_sha256"]
groups = defaultdict(dict)
with (archive / "predictions.jsonl").open() as stream:
    for row in map(json.loads, stream):
        groups[row["sample_id"]][row["candidate_index"]] = row["reward"]
assert len(groups) == 128 and all(set(group) == set(range(6)) for group in groups.values())
all_wrong = sum(not any(group.values()) for group in groups.values())
mixed = sum(0 < sum(group[i] for i in range(4)) < 4 for group in groups.values())
assert (all_wrong, mixed) == (decision["observed"]["all_wrong_6"], decision["observed"]["mixed_4"])
assert (all_wrong >= 64 and mixed < 16) == decision["gate"]["triggered"] == False
start = decision["selected_start"]
adapter = Path(start["adapter"])
assert sha256_file(adapter / "adapter_model.safetensors") == start["adapter_sha256"]
assert sha256_file(adapter / "adapter_config.json") == start["adapter_config_sha256"]
print(f"all_wrong_6={all_wrong} mixed_4={mixed} selected_start={start['name']}")
PY
```
