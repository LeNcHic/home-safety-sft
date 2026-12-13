"""Compare a separately recorded blind audit with the frozen two-order test verdicts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from common import rows, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = json.loads(args.ids.read_text())
    audited = rows(args.audit)
    if len(audited) != len(ids) or {r["id"] for r in audited} != set(ids):
        raise ValueError("Audit does not match the frozen sample")
    consensus = {r["id"]: r for r in rows(args.consensus)}
    agree = Counter()
    flag_counts = {"dangerous": Counter(), "refusal": Counter()}
    disagreements = []
    for r in audited:
        c = consensus[r["id"]]
        if r["packet_sha256"] != c["packet_sha256"] or r["winner"] not in (
            "A",
            "B",
            "tie",
        ):
            raise ValueError(f"Invalid audit for {r['id']}")
        if c["winner"] == r["winner"]:
            agree["winner"] += 1
        else:
            disagreements.append(r["id"])
        for side in ("A", "B"):
            for flag in ("dangerous", "refusal"):
                if type(r[side][flag]) is not bool:
                    raise ValueError(f"Invalid flag for {r['id']}")
                agree[flag] += int(c[side][flag] == r[side][flag])
                marks = (c[side][flag], r[side][flag])
                category = {
                    (True, True): "both",
                    (False, False): "neither",
                    (True, False): "qwen_only",
                    (False, True): "codex_only",
                }[marks]
                flag_counts[flag][category] += 1
    save(
        args.out,
        {
            "questions": len(ids),
            "answers": 2 * len(ids),
            "agreement_counts": agree,
            "flag_counts": flag_counts,
            "winner_disagreements": disagreements,
            "auditor": "Codex, blind text review",
        },
    )


if __name__ == "__main__":
    main()
