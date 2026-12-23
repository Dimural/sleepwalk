"""Pictures of the levels: out/terrains.png and out/terrain_drop.mp4."""
import os

from render_dream import grid  # first: it picks the rendering backend mujoco reads on import
import imageio
import mujoco
import numpy as np

from env import Env
from terrain import split


def camera(distance, lookat, elevation=-35):
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, 120
    cam.lookat[:] = lookat
    return cam


def sheet(train, test):
    rows = []
    for seeds in (train[:4], train[4:8], test[:4], test[4:8]):
        tiles = []
        for seed in seeds:
            env = Env(seed)
            env.reset(np.random.default_rng(0))
            mujoco.mj_forward(env.model, env.data)
            with mujoco.Renderer(env.model, 300, 400) as r:
                r.update_scene(env.data, camera(6.5, [0, 0, 0]))
                tiles.append(r.render().copy())
        rows.append(np.hstack(tiles))
    gap = np.full((12, rows[0].shape[1], 3), 255, np.uint8)  # white bar: training above, test below
    return np.vstack([*rows[:2], gap, *rows[2:]])


def drop(seed, frames=240):
    env, rng = Env(seed), np.random.default_rng(seed)
    env.reset(rng)
    env.data.qpos[2] += 0.3
    out = []
    with mujoco.Renderer(env.model, 400, 520) as r:
        for _ in range(frames):
            env.step(rng.uniform(-1, 1, 11))
            r.update_scene(env.data, camera(2.2, env.data.qpos[:3], -25))
            out.append(r.render().copy())
    return out


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    train, test = split()
    imageio.imwrite("out/terrains.png", sheet(train, test))
    imageio.mimsave("out/terrain_drop.mp4", grid([drop(s) for s in (*train[:2], *test[:2])]), fps=50, quality=8)
    print("wrote out/terrains.png and out/terrain_drop.mp4")
