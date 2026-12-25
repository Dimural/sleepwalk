"""Score the M3 runs and draw the generalization gap: out/gap.csv and out/gap.png."""
import csv
import os
import re

import numpy as np

from show_walk import load
from terrain import split
from train import Exam

COLUMNS = ("levels", "run", "train", "unseen", "new_direction", "new_ground")


def score(folder, levels):
    """Success on the training levels, unseen levels, and each kind of change alone."""
    policy = load(folder)
    train, test = split(levels)
    known, unseen = Exam(train, 512), Exam(test, 1000)
    out = [known(policy.act), unseen(policy.act)]
    toward_known, toward_unseen = known.env.direction.copy(), unseen.env.direction.copy()
    known.env.direction = toward_unseen[:512]
    unseen.env.direction = toward_known[np.arange(1000) % 512]
    return out + [known(policy.act), unseen(policy.act)]


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = sorted({r["levels"] for r in rows})
    fig, axes = plt.subplots(figsize=(8, 4.5))
    for key, colour, name in (("train", "#2f7d4f", "training levels"), ("unseen", "#c4622d", "unseen levels")):
        points = [[100 * r[key] for r in rows if r["levels"] == n] for n in sizes]
        axes.plot(range(len(sizes)), [np.mean(p) for p in points], color=colour, lw=2, label=name)
        for i, p in enumerate(points):  # every run is shown, not just the average
            axes.scatter([i] * len(p), p, color=colour, s=28, alpha=0.6, zorder=3)
    axes.set_xticks(range(len(sizes)), sizes)
    axes.set(xlabel="number of training levels", ylabel="reaches the goal (%)", ylim=(0, 102),
             title="Does it cope with levels it has never seen?")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    rows = []
    for name in sorted(os.listdir("runs")):
        if match := re.fullmatch(r"gap_levels(\d+)_run(\d+)", name):
            levels, run = map(int, match.groups())
            rows.append(dict(zip(COLUMNS, [levels, run, *score(os.path.join("runs", name), levels)])))
            print(*rows[-1].values(), flush=True)
    rows.sort(key=lambda r: (r["levels"], r["run"]))
    os.makedirs("out", exist_ok=True)
    with open("out/gap.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader(), writer.writerows(rows)
    plot(rows, "out/gap.png")
    for n in sorted({r["levels"] for r in rows}):
        gaps = [100 * (r["train"] - r["unseen"]) for r in rows if r["levels"] == n]
        print(f"{n} levels: gap {np.mean(gaps):.1f} points, runs {', '.join(f'{g:.1f}' for g in gaps)}")
