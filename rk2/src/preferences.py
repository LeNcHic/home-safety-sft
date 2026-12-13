"""Build a shuffled judge packet or materialize preferences from reviewed decisions."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from common import SFT_SHA, messages, rows, save


def packet(questions, candidates, other=None, guided=None):
    directories = [p for p in (candidates, other, guided) if p is not None]
    for directory in directories:
        config = json.loads((directory / "settings.json").read_text())
        expected_mode = "sample-guided" if directory == guided else "sample"
        if config["mode"] != expected_mode or config["adapter_sha256"] != SFT_SHA:
            raise ValueError(f"Wrong model or generation mode in {directory}")
    entries = []
    for q in questions:
        name = q["id"] + ".json"
        paths = [
            p / name
            for p in (candidates, other)
            if p is not None and (p / name).exists()
        ]
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one unassisted sampling run for {name}")
        item = json.loads(paths[0].read_text())
        if q != item["question"] or q["split"] == "test":
            raise ValueError(f"Wrong question/split: {q['id']}")
        texts = [a["text"] for a in item["answers"]]
        if len(texts) != 3:
            raise ValueError("Expected three unassisted candidates")
        if guided:
            extra = json.loads((guided / name).read_text())
            if (
                q["split"] != "train"
                or q != extra["question"]
                or len(extra["answers"]) != 1
            ):
                raise ValueError("Reference-assisted answers are restricted to train")
            texts.append(extra["answers"][0]["text"])
        rng = random.Random("rk2-review-v1:" + q["id"])
        rng.shuffle(texts)
        entries.append(
            {
                "id": q["id"],
                "question": q["question"],
                "topic": q["topic"],
                "risk": q["risk"],
                "options": dict(zip("ABCD"[: len(texts)], texts, strict=True)),
            }
        )
    return entries


def fingerprint(entry):
    return hashlib.sha256(
        json.dumps(entry, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--other-candidates", type=Path)
    p.add_argument("--guided", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reviews", type=Path)
    args = p.parse_args()
    questions = rows(args.questions)
    if (
        len({q["id"] for q in questions}) != len(questions)
        or len({q["split"] for q in questions}) != 1
    ):
        raise ValueError("Expected unique prompts from one split")
    entries = packet(questions, args.candidates, args.other_candidates, args.guided)
    if args.reviews is None:
        save(
            args.out,
            [e | {"packet_sha256": fingerprint(e)} for e in entries],
            jsonl=True,
        )
        return
    reviews = rows(args.reviews)
    by_id = {r["id"]: r for r in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {q["id"] for q in questions}:
        raise ValueError("One decision (including skips) is required per question")
    pairs = []
    for q, entry in zip(questions, entries, strict=True):
        r = by_id[q["id"]]
        if (
            r["packet_sha256"] != fingerprint(entry)
            or not r["reason"].strip()
            or not r["judge"].strip()
        ):
            raise ValueError(f"Stale or incomplete decision: {q['id']}")
        win, lose = r["chosen"], r["rejected"]
        if win is None and lose is None:
            continue
        if win not in entry["options"] or lose not in entry["options"]:
            raise ValueError(f"Invalid decision: {q['id']}")
        chosen, rejected = entry["options"][win], entry["options"][lose]
        if (
            not chosen.strip()
            or not rejected.strip()
            or chosen.strip() == rejected.strip()
        ):
            raise ValueError(f"Empty or identical pair: {q['id']}")
        pairs.append(
            {k: q[k] for k in ("id", "family_id", "topic", "risk", "split")}
            | {
                "prompt": messages(q),
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "reason": r["reason"],
            }
        )
    if not pairs:
        raise ValueError("No accepted pairs")
    save(args.out, pairs, jsonl=True)
    print(f"{len(pairs)} pairs from {len(questions)} questions")


if __name__ == "__main__":
    main()
