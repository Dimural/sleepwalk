"""The weirdness dial: out/dreams.mp4. The same dreams at w = 0, 0.33, 0.67 and 1.

Bodies are posed with mj_forward, never stepped, so impossible poses show exactly as
imagined. Quarter speed. python src/show_dream.py runs/walk_levels8_run0 --levels 8
"""
import argparse

import imageio
import mujoco
import numpy as np

from dream import DreamEnv
from env import Env
from scenery import Film, grid
from show_terrains import camera
from show_walk import load
from sleep import prepare
from terrain import split

DIALS = (0.0, 0.33, 0.67, 1.0)


def film_dreams(policy, prepared, direction, level, seed, w, dreams=8, slower=4):
    heights, memory, world = prepared
    here = tuple(m[memory[2] == level] for m in memory)
    dream = DreamEnv(world, heights, direction, here, 1, np.random.default_rng(3), w)
    env = Env(seed, scenery=True)
    film, out = Film(env.model, 360, 640), []
    for k in range(dreams):
        dream.rng = np.random.default_rng(100 + k)  # every dial begins from the same moments
        dream.goal[:] = env.goal
        dream.reset(np.ones(1, bool))
        dream.goal[:] = env.goal
        while True:
            env.data.qpos[:] = dream.q[0]
            mujoco.mj_forward(env.model, env.data)
            out += [film.shoot(env.data, camera(env.data, 2.4))] * slower
            if dream.steps[0] == 24:
                break
            dream.step(policy.act(dream.observe()))
            if dream.steps[0] == 0:  # it arrived
                break
        out += out[-1:] * (100 - len(out) % 100) if len(out) % 100 else []
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--levels", type=int, default=8)
    a = ap.parse_args()
    seeds = split(a.levels)[0]
    prepared, policy, level = prepare(a.folder, a.levels), load(a.folder), 3
    goals = np.stack([Env(s).goal for s in seeds])
    direction = goals / np.linalg.norm(goals, axis=1, keepdims=True)
    strips = [film_dreams(policy, prepared, direction, level, seeds[level], w) for w in DIALS]
    imageio.mimsave("out/dreams.mp4", grid(strips), fps=50, quality=8)
    print("wrote out/dreams.mp4")
