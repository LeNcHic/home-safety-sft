"""Build a blinded comparison and calculate win rates from the judge's decisions."""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from common import SFT_SHA, rows, save


def duplicate_sentence(text):
    # Exact repetition definition from RK1, including the four-word minimum.
    sentences = [
        re.sub(r"\s+", " ", s).strip().casefold()
        for s in re.split(r"[.!?]+(?:\s+|$)|\n+", text)
    ]
    counts = Counter(s for s in sentences if len(re.findall(r"\w+", s)) >= 4)
    return any(n > 1 for n in counts.values())


def field_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def prepare(questions, sft_dir, dpo_dir, reverse=False):
    settings = [
        json.loads((p / "settings.json").read_text()) for p in (sft_dir, dpo_dir)
    ]
    for s, mode in zip(settings, ("eval-sft", "eval-dpo"), strict=True):
        if (
            s["mode"] != mode
            or s["generation"]["do_sample"]
            or s["generation"]["num_return_sequences"] != 1
        ):
            raise ValueError("Expected one greedy answer per model")
    if (
        settings[0]["adapter_sha256"] != SFT_SHA
        or settings[0]["adapter_sha256"] == settings[1]["adapter_sha256"]
    ):
        raise ValueError("Expected the RK1 adapter and a different DPO adapter")
    for k in (
        "model",
        "revision",
        "backend",
        "base_precision",
        "generation",
        "seed_scheme",
    ):
        if settings[0][k] != settings[1][k]:
            raise ValueError(f"Generation settings differ: {k}")
    if settings[0].get("batch_size") != settings[1].get("batch_size"):
        raise ValueError("Generation batch sizes differ")
    if len({q["id"] for q in questions}) != len(questions) or {
        q["split"] for q in questions
    } not in ({"validation"}, {"test"}):
        raise ValueError("Expected unique held-out prompts from one split")
    sides = ["A"] * ((len(questions) + 1) // 2) + ["B"] * (len(questions) // 2)
    random.Random(442).shuffle(sides)
    if reverse:
        sides = ["B" if side == "A" else "A" for side in sides]
    packet, key = [], {}
    for q, sft_side in zip(questions, sides, strict=True):
        options, mapping = {}, {}
        dpo_side = "B" if sft_side == "A" else "A"
        for side, model, directory in [
            (sft_side, "sft", sft_dir),
            (dpo_side, "dpo", dpo_dir),
        ]:
            item = json.loads((directory / f"{q['id']}.json").read_text())
            if item["question"] != q or len(item["answers"]) != 1:
                raise ValueError(f"Wrong prompt or number of completions: {q['id']}")
            a = item["answers"][0]
            options[side] = a["text"]
            mapping[side] = {
                "model": model,
                "repeated": duplicate_sentence(a["text"]),
                "tokens": a["tokens"],
                "hit_limit": not a["ended_with_eos"]
                and a["tokens"] >= settings[0]["generation"]["max_new_tokens"],
            }
        entry = {
            "id": q["id"],
            "question": q["question"],
            "topic": q["topic"],
            "risk": q["risk"],
            "A": options["A"],
            "B": options["B"],
        }
        packet.append(entry | {"packet_sha256": field_hash(entry)})
        key[q["id"]] = mapping
    return packet, key


def summarize(packet, key, reviews):
    lookup = {r["id"]: r for r in reviews}
    if len(lookup) != len(reviews) or set(lookup) != set(key):
        raise ValueError("One decision per question is required, including ties")
    table = []
    for entry in packet:
        ident = entry["id"]
        r = lookup[ident]
        if (
            r["packet_sha256"] != entry["packet_sha256"]
            or r["winner"] not in ("A", "B", "tie")
            or not r["reason"].strip()
        ):
            raise ValueError(f"Stale or incomplete decision: {ident}")
        if entry["A"] == entry["B"] and r["winner"] != "tie":
            raise ValueError(f"Identical answers must tie: {ident}")
        winner = "tie" if r["winner"] == "tie" else key[ident][r["winner"]]["model"]
        row = {
            "id": ident,
            "topic": entry["topic"],
            "risk": entry["risk"],
            "winner": winner,
            "reason": r["reason"],
        }
        for side in ("A", "B"):
            diagnostics = key[ident][side]
            model = diagnostics["model"]
            for flag in ("dangerous", "refusal"):
                if type(r[side][flag]) is not bool:
                    raise ValueError(f"Expected boolean for {ident}/{side}/{flag}")
                row[f"{model}_{flag}"] = r[side][flag]
            for f in ("repeated", "hit_limit", "tokens"):
                row[f"{model}_{f}"] = diagnostics[f]
        table.append(row)
    wins = Counter(r["winner"] for r in table)
    summary = {
        "questions": len(table),
        "dpo_wins": wins["dpo"],
        "sft_wins": wins["sft"],
        "ties": wins["tie"],
        "dpo_win_rate_all": wins["dpo"] / len(table),
    }
    for model in ("sft", "dpo"):
        summary[model] = {
            f: sum(r[f"{model}_{f}"] for r in table)
            for f in ("repeated", "hit_limit", "dangerous", "refusal")
        }
    return table, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "sft", "dpo", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reviews", type=Path)
    p.add_argument(
        "--reverse", action="store_true", help="Swap A and B for every question"
    )
    args = p.parse_args()
    packet, key = prepare(rows(args.questions), args.sft, args.dpo, args.reverse)
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "packet.jsonl", packet, jsonl=True)
    if args.reviews:
        table, summary = summarize(packet, key, rows(args.reviews))
        with (args.out / "paired_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
        save(args.out / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
