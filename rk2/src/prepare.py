"""Rebuild safe-to-prompt splits from the frozen RK1 dataset."""

import argparse
import json
from collections import Counter
from pathlib import Path

from common import DATA, SYSTEM, digest, rows, save

# Eight topics and two extra questions from higher-risk domains.
PILOT = [1, 4, 7, 10, 13, 17, 19, 22, 14, 21]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rk1", type=Path)
    args = p.parse_args()
    source = args.rk1 / "data/v1"
    manifest = json.loads((source / "manifest.json").read_text())
    family_splits, used_questions = {}, set()
    by_split, source_hashes, guidance = {}, {}, []
    for split, filename in [
        ("train", "train.jsonl"),
        ("validation", "validation_questions.jsonl"),
        ("test", "test_questions.jsonl"),
    ]:
        path = source / filename
        source_hashes[filename] = digest(path)
        if manifest["sha256"][filename] != source_hashes[filename]:
            raise ValueError(f"Source checksum mismatch: {filename}")
        questions = []
        for row in rows(path):
            question = row.get("question")
            if split == "train":
                system, user, _ = row["messages"]
                assert (
                    system == {"role": "system", "content": SYSTEM}
                    and user["role"] == "user"
                )
                question = user["content"]
            if split == "train":
                hints = {"reference": row["messages"][-1]["content"]}
            else:
                hints = {k: row[k] for k in ("expected_elements", "forbidden_actions")}
            guidance.append({"id": row["id"], "source_ids": row["source_ids"], **hints})
            norm = " ".join(question.casefold().split())
            if (
                family_splits.get(row["family_id"], split) != split
                or norm in used_questions
                or row["split"] != split
            ):
                raise ValueError(f"Duplicate scenario or wrong split: {row['id']}")
            family_splits[row["family_id"]] = split
            used_questions.add(norm)
            questions.append(
                {k: row[k] for k in ("id", "family_id", "split", "topic", "risk")}
                | {"question": question}
            )
        assert (
            len(questions)
            == manifest["counts"][split]
            == len({r["id"] for r in questions})
        )
        by_split[split] = questions
        save(DATA / f"{split}.jsonl", questions, jsonl=True)

    save(DATA / "judge_guidance.jsonl", guidance, jsonl=True)
    train = {r["id"]: r for r in by_split["train"]}
    pilot = [train[f"train_{n:03}"] for n in PILOT]
    assert len({r["topic"] for r in pilot}) == 8
    save(DATA / "pilot.jsonl", pilot, jsonl=True)
    save(
        DATA / "manifest.json",
        {
            "source_sha256": source_hashes,
            "counts": {s: len(q) for s, q in by_split.items()},
            "pilot_ids": [r["id"] for r in pilot],
            "pilot_risk": Counter(r["risk"] for r in pilot),
        },
    )


if __name__ == "__main__":
    main()
