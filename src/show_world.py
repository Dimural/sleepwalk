"""Real movement beside imagined movement: out/imagined.mp4.

Both start from the same moment and get the same actions. The left body obeys physics.
The right one only follows the world model's predictions, posed with mj_forward.

python src/show_world.py runs/walk_levels8_run0
"""
import sys

import imageio
import mujoco
import numpy as np
import torch

from env import Env
from render_dream import grid
from scenery import Film
from show_terrains import camera
from show_walk import load
from world import WorldModel


def load_world(folder):
    model = WorldModel()
    model.load_state_dict(torch.load(f"{folder}/world.pt", map_location="cpu"))
    return model


def side_by_side(policy, world, seed, steps=50, clips=3, slower=4):
    """`clips` imagined seconds in a row, each starting again from the real body."""
    env, rng = Env(seed, scenery=True), np.random.default_rng(seed + 5)
    ghost = mujoco.MjData(env.model)
    film = Film(env.model, 360, 640)
    real, imagined = [], []
    for _ in range(clips):
        obs = env.reset(rng)
        for _ in range(int(rng.integers(5, 25))):
            obs = env.step(policy.act(obs[None])[0])[0]
        q, v = env.data.qpos[None].copy(), env.data.qvel[None].copy()
        for _ in range(steps):
            action = policy.act(obs[None])
            q, v = world.step(q, v, action, env.heights[None], np.zeros(1, int))
            obs, _, terminated, truncated = env.step(action[0])
            ghost.qpos[:] = q[0]
            mujoco.mj_forward(env.model, ghost)
            view = camera(env.data, 2.2)  # one camera for both, so any drift shows
            real += [film.shoot(env.data, view)] * slower
            imagined += [film.shoot(ghost, view)] * slower
            if terminated or truncated:
                break
    return real, imagined


if __name__ == "__main__":
    policy, world = load(sys.argv[1]), load_world(sys.argv[1])
    strips = [s for seed in (3, 2) for s in side_by_side(policy, world, seed)]
    frames = min(map(len, strips))
    imageio.mimsave("out/imagined.mp4", grid([s[:frames] for s in strips]), fps=50, quality=8)
    print("wrote out/imagined.mp4,", frames, "frames")
