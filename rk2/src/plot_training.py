"""Plot actual trainer log entries without smoothing or interpolation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    history = json.loads((args.run / "history.json").read_text())
    initial = json.loads((args.run / "initial.json").read_text())
    history = [initial | {"step": 0}, *history]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.15), constrained_layout=True)
    panels = [
        ("DPO loss", ["loss", "eval_loss"], ["train", "validation"]),
        (
            "Средняя награда",
            ["rewards/chosen", "rewards/rejected"],
            ["chosen", "rejected"],
        ),
        (
            "Разница наград",
            ["rewards/margins", "eval_rewards/margins"],
            ["train", "validation"],
        ),
    ]
    for ax, (ylabel, keys, labels) in zip(axes, panels, strict=True):
        for key, label in zip(keys, labels, strict=True):
            pts = [(e["step"], e[key]) for e in history if "step" in e and key in e]
            if pts:
                ax.plot(*zip(*pts), marker="o", markersize=3, label=label)
        ax.set(xlabel="Шаг оптимизатора", ylabel=ylabel)
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend()
    fig.savefig(args.run / "training.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
