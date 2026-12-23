"""Pictures of the levels: out/terrains.png and out/terrain_drop.mp4."""
import os

import imageio
import mujoco
import numpy as np

from env import Env
from render_dream import grid
from scenery import Film
from terrain import split


def camera(data, distance, azimuth=120):
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = distance, -10, azimuth
    cam.lookat[:] = data.qpos[:3] + [0, 0, 0.1]
    return cam


def still(seed):
    env = Env(seed, scenery=True)
    env.reset(np.random.default_rng(0))
    for _ in range(40):  # let it settle on its feet
        env.step(np.zeros(11))
    return Film(env.model, 360, 640).shoot(env.data, camera(env.data, 4.2))


def sheet(train, test):
    rows = [np.hstack([still(s) for s in seeds]) for seeds in (train[:4], train[4:8], test[:4], test[4:8])]
    gap = np.full((16, rows[0].shape[1], 3), 255, np.uint8)  # white bar: training above, test below
    return np.vstack([*rows[:2], gap, *rows[2:]])


def drop(seed, frames=300):
    """Drop the creature and let it twitch at random while the camera drifts around it."""
    env, rng = Env(seed, scenery=True), np.random.default_rng(seed)
    env.reset(rng)
    env.data.qpos[2] += 0.3
    film, out = Film(env.model, 540, 960), []
    for i in range(frames):
        env.step(rng.uniform(-1, 1, 11))
        out.append(film.shoot(env.data, camera(env.data, 3.0, 100 + 40 * i / frames)))
    return out


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    train, test = split()
    imageio.imwrite("out/terrains.png", sheet(train, test))
    print("wrote out/terrains.png")
    imageio.mimsave("out/terrain_drop.mp4", grid([drop(s) for s in train[:4]]), fps=50, quality=8)
    print("wrote out/terrain_drop.mp4")
