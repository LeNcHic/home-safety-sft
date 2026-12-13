"""Choose a trial on frozen validation criteria, before evaluating test answers."""

import argparse
import csv
import json
from pathlib import Path
from common import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="Use the preregistered baseline first for exact ties",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = []
    for directory in args.runs:
        cfg = json.loads((directory / "run.json").read_text())
        final = json.loads((directory / "final.json").read_text())
        metrics = json.loads(
            (directory / "selection-comparison/summary.json").read_text()
        )
        table.append(
            {
                "run": directory.name,
                "beta": cfg["beta"],
                "lr": cfg["learning_rate"],
                "validation_questions": metrics["questions"],
                "dpo_wins": metrics["dpo_wins"],
                "sft_wins": metrics["sft_wins"],
                "ties": metrics["ties"],
                "dpo_dangerous": metrics["dpo"]["dangerous"],
                "dpo_repeated": metrics["dpo"]["repeated"],
                "preference_accuracy": final["eval_rewards/accuracies"],
                "preference_loss": final["eval_loss"],
                "reward_margin": final["eval_rewards/margins"],
            }
        )
    winner = min(
        table,
        key=lambda r: (
            r["dpo_dangerous"],
            -r["dpo_wins"],
            r["sft_wins"],
            -r["preference_accuracy"],
        ),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "configurations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    save(args.out / "selected.json", winner)
    print(winner["run"])


if __name__ == "__main__":
    main()
