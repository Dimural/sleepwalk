"""Give a trained walker a night of sleep and see how it copes with unseen levels.

python src/sleep.py runs/gap_levels4_run0 --levels 4 --condition dream --w 0.4

Every condition starts from the same walker and makes the same number of updates:
  awake         more real practice on the same training levels
  dream         imagined practice from remembered moments, weirdness set by --w
  random_start  imagined practice from random poses, no weirdness
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from dream import WEIRD, DreamEnv
from env import VecEnv
from ppo import train
from show_walk import load
from terrain import split
from train import Exam
from train_world import collect
from world import WorldModel, change, features, fit

NIGHT = 6_000_000  # decisions, half as many as the day


def prepare(folder, levels):
    """The day's memories and world model, made once per walker and then reused."""
    path, rng = os.path.join(folder, "world.pt"), np.random.default_rng(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    heights, (q, v, action, q2, v2, level) = collect(load(folder), split(levels)[0], 2000, rng)
    world = WorldModel().to(device)
    if os.path.exists(path):
        world.load_state_dict(torch.load(path, map_location=device))
    else:
        fit(world, features(q, v, action, heights, level), change(q, v, q2, v2), 20000)
        torch.save(world.state_dict(), path)
    return heights, (q, v, level), world


def night(folder, levels, condition, w=0.0, steps=NIGHT, seed=0, n=512, weird=WEIRD, prepared=None):
    policy, seeds, rng = load(folder), split(levels)[0], np.random.default_rng([seed, 2])
    real = VecEnv(seeds, max(n, levels), rng, near=0.3)
    if condition == "awake":
        env = real
    else:
        heights, memory, world = prepared or prepare(folder, levels)
        env = DreamEnv(world, heights, real.direction[:levels], memory, n, rng, w,
                       condition == "random_start", weird)
    updates = train(env, policy, steps, seed, lambda *_: None)
    return policy, updates


def night_name(condition, w):
    return f"night_{condition}" + (f"_w{w:g}" if condition == "dream" else "")


def sleep(folder, levels, condition, w=0.0, steps=NIGHT, prepared=None):
    """One night, scored before and after, saved in the walker's folder."""
    began = time.time()
    exams = Exam(split(levels)[0], 512), Exam(split()[1], 1000)
    before = [float(exam(load(folder).act)) for exam in exams]
    policy, updates = night(folder, levels, condition, w, steps, prepared=prepared)
    after = [float(exam(policy.act)) for exam in exams]
    out = os.path.join(folder, night_name(condition, w))
    os.makedirs(out, exist_ok=True)
    torch.save(policy.state_dict(), os.path.join(out, "policy.pt"))
    result = dict(condition=condition, w=w, updates=updates, train_before=before[0], unseen_before=before[1],
                  train=after[0], unseen=after[1], minutes=round((time.time() - began) / 60, 1))
    with open(os.path.join(out, "result.json"), "w") as f:  # last, so it marks a finished night
        json.dump(result, f, indent=1)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--condition", choices=("awake", "dream", "random_start"), default="dream")
    ap.add_argument("--w", type=float, default=0.0)
    ap.add_argument("--steps", type=float, default=NIGHT)
    a = ap.parse_args()
    print(sleep(a.folder, a.levels, a.condition, a.w, int(a.steps)))
