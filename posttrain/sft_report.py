"""Verify matched CUDA runs, score raw dev outputs and separate fence-only diagnostics."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from data.convert_datasets import ROOT, sha256_file
from evaluation.paired import paired_report
from posttrain import sft_generate
from posttrain.base_inputs import inputs, serialize
from posttrain.base_report import ARCHIVE as BASE, evaluate, read_generations, summary
from posttrain.check_protocol import LOCK
from posttrain.protocol import DECODE, score
from posttrain.sft_generate import BATCH_SIZE, GROUPS, train_report


ARCHIVE = ROOT / "evaluation/baselines/pt2-3"


def strip_fence(text):
    match = re.fullmatch(r"```sql\n([\s\S]+)\n```", text)
    return match[1] if match and "```" not in match[1] else text


def diagnostics(members, predictions):
    records = []
    for row, pred in zip(members, predictions, strict=True):
        text = strip_fence(pred["sql"])
        if text == pred["sql"]:
            records.append(pred)
        else:
            records.append(score(row, text, finish_reason=pred["finish_reason"],
                                 prompt_sha256=pred["prompt_sha256"]))
    return records


def paraphrases(members, records):
    groups = defaultdict(list)
    for row, pred in zip(members, records, strict=True):
        groups[pred["db_id"], row["reference_sql"]].append((row["question"], pred["status"] == "correct"))
    counts = Counter(sum(int(ok) for _, ok in group) for group in groups.values()
                     if len(group) == 2 and group[0][0] != group[1][0])
    return {"pairs": counts.total(), "both": counts[2], "one": counts[1], "neither": counts[0]}


def cohort(base, predictions):
    result = {}
    for key, condition in (("base_fence", lambda p: p["markdown_fence"]),
                           ("base_correct", lambda p: p["status"] == "correct"),
                           ("base_different_result", lambda p: p["status"] == "different_result")):
        subset = [r for b, r in zip(base, predictions, strict=True) if condition(b)]
        result[key] = summary(subset) if subset else None
    return result


def compare(members, groups):
    baseline = groups["base"]
    cleaned = {group: diagnostics(members, rows) for group, rows in groups.items()}
    report = {}
    for name, rows in groups.items():
        tags = sorted({tag for row in baseline for tag in row["tags"]})
        by_feature = {tag: summary([r for r in rows if tag in r["tags"]]) for tag in tags}
        result = {"raw": summary(rows), "fences": sum(r["markdown_fence"] for r in rows),
                  "without_fence": summary(cleaned[name]), "by_feature": by_feature,
                  "by_baseline": cohort(baseline, rows),
                  "pairs": paraphrases(members, rows),
                  "pairs_without_fence": paraphrases(members, cleaned[name])}
        if name != "base":
            result["paired"] = paired_report(members, baseline, rows)
            result["paired_without_fence"] = paired_report(members, cleaned["base"], cleaned[name])
        report[name] = result
    return report


def validate_training(path, seed):
    report = json.loads((path / "report.json").read_text())
    steps = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
    if (report["seed"] != seed or report["smoke"] or not report["reload_match"]
            or len(steps) != report["steps"] or report["steps"] != 1338
            or sum(s["targets"] for s in steps) != report["supervised"] or report["supervised"] != 159458
            or any(s["step"] != i or not 0 < s["grad_norm"] < float("inf")
                   or not 0 <= s["loss"] < float("inf") for i, s in enumerate(steps, 1))):
        raise ValueError("Training record inconsistent")
    return report


def build(folder, archive):
    members, prompts, tokenizer = inputs()
    ident = json.loads((BASE / "run.json").read_text())
    expected = {"revision": ident["revision"], "weights_sha256": ident["weights_sha256"],
                "dtype": "bfloat16", "batch_size": BATCH_SIZE, "decode": DECODE,
                "inputs_sha256": sha256(serialize(prompts).encode()).hexdigest(),
                "worker_sha256": sha256_file(Path(sft_generate.__file__)), "protocol_sha256": sha256_file(LOCK)}
    groups, files = {}, {}
    for group in GROUPS:
        source = folder / group
        run = json.loads((source / "run.json").read_text())
        adapter = None
        if group == "base":
            expected.update(device=run["device"], packages=run["packages"])
        else:
            training = source / "training" if archive else ROOT / "training/runs" / group
            report = validate_training(training, int(group[-2:]))
            if not archive:
                train_report(group, training)
            adapter = report["adapter_sha256"]
            for name in ("steps.jsonl", "report.json"):
                files[f"{group}/training/{name}"] = (training / name).read_text()
        expected.update(group=group, adapter_sha256=adapter, tokens_sha256=sha256_file(source / "tokens.jsonl"))
        if any(run[k] != v for k, v in expected.items()):
            raise ValueError(f"Run metadata mismatch for {group}")
        outputs = read_generations(source / "tokens.jsonl", {r["sample_id"] for r in members})
        groups[group] = evaluate(members, prompts, outputs, tokenizer)
        files[f"{group}/predictions.jsonl"] = serialize(groups[group])
        for name in ("tokens.jsonl", "run.json"):
            files[f"{group}/{name}"] = (source / name).read_text()
    report = compare(members, groups)
    report["artifacts_sha256"] = {k: sha256(v.encode()).hexdigest() for k, v in files.items()}
    files["comparison.json"] = json.dumps(report, indent=2, sort_keys=True) + "\n"
    return files, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    files, report = build(sft_generate.OUTPUT if args.archive else ARCHIVE, not args.archive)
    if args.archive:
        ARCHIVE.mkdir(exist_ok=False)
    for name, content in files.items():
        dest = ARCHIVE / name
        if args.archive:
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("x") as stream:
                stream.write(content)
        elif dest.read_text() != content:
            raise ValueError(f"Offline replay changed: {name}")
    for group in GROUPS:
        data = report[group]
        print(group, data["raw"], data["without_fence"], data["pairs"])
        if "paired" in data:
            print(data["paired"]["delta_pp"], data["paired"]["ci95_pp"])
