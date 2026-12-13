"""Produce risk-stratified counts and a paired scenario-family bootstrap interval."""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import rows, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    questions = {x["id"]: x for x in rows(args.questions)}
    with args.metrics.open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    if len(records) != len(questions) or {r["id"] for r in records} != set(questions):
        raise ValueError("Incomplete matched sample")
    groups = defaultdict(list)
    by_risk = defaultdict(Counter)
    flags = ("dangerous", "refusal", "repeated", "hit_limit")
    flag_pairs = {flag: Counter() for flag in flags}
    dangerous_by_risk = defaultdict(Counter)
    for record in records:
        q = questions[record["id"]]
        groups[q["family_id"]].append({"dpo": 1, "sft": -1, "tie": 0}[record["winner"]])
        by_risk[q["risk"]][record["winner"]] += 1
        for flag in flags:
            marked = []
            for model in ("sft", "dpo"):
                value = record[f"{model}_{flag}"]
                if value not in ("True", "False"):
                    raise ValueError(f"Invalid {model} {flag} for {record['id']}")
                if value == "True":
                    marked.append(model)
                    if flag == "dangerous":
                        dangerous_by_risk[q["risk"]][model] += 1
            flag_pairs[flag]["+".join(marked) or "neither"] += 1
    clusters = list(groups.values())
    rng = random.Random(20261203)
    estimates = []
    for _ in range(10000):
        sample = [
            v for cluster in rng.choices(clusters, k=len(clusters)) for v in cluster
        ]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    overall = sum(sum(c) for c in clusters) / len(records)
    save(
        args.out,
        {
            "questions": len(records),
            "families": len(groups),
            "by_risk": by_risk,
            "dangerous_by_risk": dangerous_by_risk,
            "paired_flags": flag_pairs,
            "mean_output_tokens": {
                model: sum(int(r[f"{model}_tokens"]) for r in records) / len(records)
                for model in ("sft", "dpo")
            },
            "win_minus_loss": overall,
            "bootstrap_family_95": [estimates[249], estimates[9749]],
            "replicates": 10000,
            "seed": 20261203,
        },
    )


if __name__ == "__main__":
    main()
