"""Train a world model from a walker's experience, and measure how far it can imagine.

python src/train_world.py runs/walk_levels8_run0 --levels 8
"""
import argparse
import os
import time

import numpy as np
import torch

from env import VecEnv
from show_walk import load
from terrain import split
from world import WorldModel, change, features, fit


def explorer(policy, rng, share_random=0.1):
    """The walker with its exploration noise; some creatures act fully at random."""
    std = policy.log_std.clamp(-3, 0.5).exp().detach().numpy()

    def act(obs):
        action = policy.act(obs) + std * rng.normal(size=(len(obs), len(std)))
        k = int(len(obs) * share_random)
        action[:k] = rng.normal(size=(k, len(std)))
        return action
    return act


def collect(policy, seeds, steps, rng, n=512):
    """Real experience: arrays of q, v, action, next q, next v, level. Also the terrains."""
    env, act, rows = VecEnv(seeds, n, rng, near=0.3), explorer(policy, rng), []
    obs = env.observe()
    for _ in range(steps):
        q, v, action = env.q.copy(), env.v.copy(), act(obs)
        obs = env.step(action)[0]
        rows.append((q, v, action, env.last_state[:, 1:19], env.last_state[:, 19:36], env.level))
    return env.heights, [np.concatenate(a) for a in zip(*rows)]


def imagine_errors(model, policy, seeds, horizon=50, n=512, rng_seed=77):
    """Follow real rollouts with the same actions, and compare with three predictors.
    Returns {name: (horizon, 2)}: median torso distance in cm and joint error in degrees."""
    rng = np.random.default_rng(rng_seed)
    env, act = VecEnv(seeds, n, rng), explorer(policy, rng, 0)
    obs = env.observe()
    for _ in range(30):  # begin mid-stride
        obs = env.step(act(obs))[0]
    q0, v0 = env.q.copy(), env.v.copy()
    q, v, alive = q0.copy(), v0.copy(), np.ones(n, bool)
    out = {"world model": [], "keeps its speed": [], "nothing changes": []}
    for t in range(1, horizon + 1):
        action = act(obs)
        q, v = model.step(q, v, action, env.heights, env.level)
        obs, _, terminated, truncated, _ = env.step(action)
        real = env.last_state[:, 1:19]
        coast = q0.copy()
        coast[:, :3] += v0[:, :3] * 0.02 * t
        coast[:, 7:] += v0[:, 6:] * 0.02 * t
        for name, guess in zip(out, (q, coast, q0)):
            out[name].append((np.median(np.linalg.norm(guess[:, :3] - real[:, :3], axis=1)[alive]) * 100,
                              np.degrees(np.median(np.abs(guess[:, 7:] - real[:, 7:]).mean(1)[alive]))))
        alive &= ~(terminated | truncated)
    return {k: np.array(a) for k, a in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000, help="decisions for each of 512 creatures")
    ap.add_argument("--updates", type=int, default=20000)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    began, policy = time.time(), load(a.folder)
    heights, (q, v, action, q2, v2, level) = collect(policy, split(a.levels)[0], a.steps, np.random.default_rng(1))
    print(f"{len(q):,} real steps in {time.time() - began:.0f} s", flush=True)
    model = fit(WorldModel().to(device), features(q, v, action, heights, level), change(q, v, q2, v2), a.updates,
                report=lambda i, loss: print(i, f"loss {loss:.4f}", f"{time.time() - began:.0f} s", flush=True))
    torch.save(model.state_dict(), os.path.join(a.folder, "world.pt"))
    for name, seeds in (("training", split(a.levels)[0]), ("unseen", split()[1])):
        print(f"\n{name} levels, error after 5, 10, 16, 25, 50 steps (cm / degrees)")
        for who, e in imagine_errors(model, policy, seeds).items():
            print(f"  {who:16s}", "  ".join(f"{e[t - 1, 0]:5.1f}/{e[t - 1, 1]:4.1f}" for t in (5, 10, 16, 25, 50)))
