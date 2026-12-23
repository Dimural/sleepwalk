"""Train a walker: python src/train.py --run 0. Writes runs/<name>/policy.pt and log.csv."""
import argparse
import csv
import os
import time

import numpy as np
import torch

from env import VecEnv
from ppo import Policy, train
from terrain import split

START, FULL = 0.4, 1.5  # farthest goal at the beginning and at the end, metres


class Exam:
    """Share of attempts that reach a goal 1.5 m away. Each creature gets one try, and
    every call repeats the same tries, so scores can be compared."""

    def __init__(self, seeds, attempts, rng_seed=1000):
        self.env, self.rng_seed = VecEnv(seeds, attempts, np.random.default_rng(), far=FULL), rng_seed

    def __call__(self, act):
        env = self.env
        env.rng = np.random.default_rng(self.rng_seed)
        env.reset(np.ones(env.n, bool))
        obs, reached, over = env.observe(), np.zeros(env.n, bool), np.zeros(env.n, bool)
        while not over.all():
            obs, reward, terminated, truncated, _ = env.step(act(obs))
            reached |= (reward > 0) & ~over
            over |= terminated | truncated
        return reached.mean()


def run(name, seeds, run_seed, total_steps, n_envs=512):
    folder = os.path.join("runs", name)
    os.makedirs(folder, exist_ok=True)
    torch.manual_seed(run_seed)
    env = VecEnv(seeds, n_envs, np.random.default_rng(run_seed), far=START, near=0.3)
    policy = Policy(env.observe().shape[1], 11)
    exams = Exam(seeds, 128), Exam(split()[1], 200)
    began, recent, batches = time.time(), [], 0
    with open(os.path.join(folder, "log.csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["steps", "minutes", "farthest_goal", "practice_success", "train_success", "unseen_success"])

        def on_batch(steps, finished, reached):
            nonlocal recent, batches
            batches += 1
            recent.append((finished, reached))
            finished, reached = np.sum(recent, 0)
            rate = reached / max(finished, 1)
            if finished >= 2 * n_envs:  # enough attempts to judge the current distance
                if rate > 0.75:
                    env.far = min(env.far + 0.1, FULL)
                recent = []
            if batches % 20 == 0:
                row = [steps, round((time.time() - began) / 60, 2), round(env.far, 2), round(rate, 3),
                       *(round(exam(policy.act), 3) for exam in exams)]
                log.writerow(row), f.flush()
                print(*row, "std", round(policy.log_std.exp().mean().item(), 2), flush=True)
                torch.save(policy.state_dict(), os.path.join(folder, "policy.pt"))

        updates = train(env, policy, total_steps, run_seed, on_batch)
    torch.save(policy.state_dict(), os.path.join(folder, "policy.pt"))
    print(f"{name}: {updates} updates in {(time.time() - began) / 60:.1f} min")
    return policy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0, help="random seed for this run")
    ap.add_argument("--levels", type=int, default=8, help="number of training levels")
    ap.add_argument("--steps", type=float, default=8e6)
    ap.add_argument("--name")
    a = ap.parse_args()
    run(a.name or f"walk_levels{a.levels}_run{a.run}", split(a.levels)[0], a.run, int(a.steps))
