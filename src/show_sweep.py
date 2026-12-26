"""Judge the main experiment by the rules in docs/milestones/m6-sweep.md.
Writes out/sweep.csv and out/sweep.png. python src/show_sweep.py
"""
import csv
import glob
import json
import os

import numpy as np

from sweep import LEVELS, NIGHTS, WALKERS, night_name

T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}  # two-sided 95% t values by number of walkers


def paired(a, b):
    """Mean of a - b over walkers and its 95% interval, in percentage points."""
    d = 100 * (np.asarray(a) - np.asarray(b))
    half = T95[len(d)] * d.std(ddof=1) / len(d) ** 0.5
    return d.mean(), d.mean() - half, d.mean() + half


def read():
    """{night: (walkers, 2) array of training and unseen success}, for complete walkers."""
    scores = {name: [] for name in ["day only", *(night_name(*n) for n in NIGHTS)]}
    for walker in range(WALKERS):
        folder = f"runs/gap_levels{LEVELS}_run{walker}"
        if len(glob.glob(f"{folder}/night_*/result.json")) < len(NIGHTS):
            continue
        for n in NIGHTS:
            with open(os.path.join(folder, night_name(*n), "result.json")) as f:
                r = json.load(f)
            scores[night_name(*n)].append((r["train"], r["unseen"]))
        scores["day only"].append((r["train_before"], r["unseen_before"]))
    return {k: np.array(v) for k, v in scores.items()}


def plot(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dials = sorted(w for c, w in NIGHTS if c == "dream")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, column, title in ((axes[0], 1, "Unseen levels (the main measure)"), (axes[1], 0, "Its own training levels")):
        lines = 100 * np.array([scores[night_name("dream", w)][:, column] for w in dials])
        ax.plot(dials, lines, color="#6b4fa0", alpha=0.25, lw=1)
        ax.plot(dials, lines.mean(1), color="#6b4fa0", lw=2.5, marker="o", label="dreams")
        for name, colour, style in (("day only", "#555555", "-"), ("night_awake", "#c4622d", "--"), ("night_random_start", "#2f7d4f", ":")):
            ax.axhline(100 * scores[name][:, column].mean(), color=colour, ls=style, lw=1.8,
                       label=name.replace("night_", "").replace("_", " "))
        ax.set(xlabel="weirdness w", title=title, ylim=(0, 102))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("reaches the goal (%)")
    axes[1].legend(frameon=False, loc="lower left")
    fig.suptitle(f"Average of {lines.shape[1]} walkers; faint lines are single walkers")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    scores = read()
    count = len(scores["day only"])
    if count < 2:
        raise SystemExit(f"only {count} walkers have finished every night")
    os.makedirs("out", exist_ok=True)
    with open("out/sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["night", "walker", "train", "unseen"])
        writer.writerows([k, i, *row] for k, v in scores.items() for i, row in enumerate(v))
    plot(scores, "out/sweep.png")
    print(f"{count} walkers\n{'night':20s} train unseen   gap")
    for name, s in scores.items():
        train, unseen = 100 * s.mean(0)
        print(f"{name:20s} {train:5.1f}  {unseen:5.1f} {train - unseen:5.1f}")
    print("\nunseen success, difference in points (95% interval)")
    unseen = {k: v[:, 1] for k, v in scores.items()}
    dreams = [night_name(*n) for n in sorted(NIGHTS) if n[0] == "dream"]
    for against in ("day only", "night_awake", "night_dream_w0", "night_dream_w1", "night_random_start"):
        for name in dreams if against != "day only" else [k for k in unseen if k != "day only"]:
            if name != against:
                mean, low, high = paired(unseen[name], unseen[against])
                print(f"  {name:20s} vs {against:20s} {mean:+6.1f}  ({low:+.1f} to {high:+.1f}){' *' if low > 0 or high < 0 else ''}")
