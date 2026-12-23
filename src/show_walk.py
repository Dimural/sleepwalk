"""Show trained walkers: out/walk.mp4 and out/training.png.

python src/show_walk.py runs/walk_levels8_run0 runs/walk_levels8_run1 runs/walk_levels8_run2
"""
import csv
import os
import sys

import imageio
import numpy as np
import torch

from env import Env
from ppo import Policy
from render_dream import grid
from scenery import Film
from show_terrains import camera


def load(folder):
    weights = torch.load(os.path.join(folder, "policy.pt"))
    policy = Policy(len(weights["mean"]), len(weights["log_std"]))
    policy.load_state_dict(weights)
    return policy


def film(act, seed, frames=300):
    """One creature on one level. It starts again whenever an attempt ends."""
    env, rng = Env(seed, scenery=True), np.random.default_rng(seed)
    shots, out, obs = Film(env.model, 360, 640), [], env.reset(rng)
    while len(out) < frames:
        obs, _, terminated, truncated = env.step(act(obs[None])[0])
        out.append(shots.shoot(env.data, camera(env.data, 2.6)))
        if terminated or truncated:
            out += out[-1:] * 15  # hold the arrival for a moment
            obs = env.reset(rng)
    return out[:frames]


def plot(folders, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(figsize=(8, 4.5))
    for i, folder in enumerate(folders):
        with open(os.path.join(folder, "log.csv")) as f:
            rows = list(csv.DictReader(f))
        steps = [float(r["steps"]) / 1e6 for r in rows]
        for key, colour, name in (("train_success", "#2f7d4f", "training levels"),
                                  ("unseen_success", "#c4622d", "unseen levels")):
            axes.plot(steps, [100 * float(r[key]) for r in rows], color=colour, lw=1.8, alpha=0.8,
                      label=name if i == 0 else None)
    axes.axhline(80, color="#888", lw=1, ls="--")
    axes.set(xlabel="practice (million decisions)", ylabel="reaches the goal (%)", ylim=(0, 102),
             title=f"Learning to walk with goal-only reward, {len(folders)} runs")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    folders = sys.argv[1:]
    os.makedirs("out", exist_ok=True)
    plot(folders, "out/training.png")
    policy, rng = load(folders[0]), np.random.default_rng(0)
    rand = lambda obs: rng.normal(0, 1, (len(obs), 11))
    # Trained on the left, random on the right.
    videos = [film(act, seed) for seed in (0, 1, 2, 3) for act in (policy.act, rand)]
    pages = [grid(videos[:4]), grid(videos[4:])]
    imageio.mimsave("out/walk.mp4", pages[0] + pages[1], fps=50, quality=8)
    print("wrote out/training.png and out/walk.mp4")
