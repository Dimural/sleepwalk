"""Levels: a terrain and a goal, both fixed by one integer seed.

Heights are an (N, N) grid in metres, row = y and column = x, centred on the start.
"""
import numpy as np

HALF, CELL = 3.0, 0.05            # arena half-width and grid spacing, metres
N = round(2 * HALF / CELL) + 1
MIN_HEIGHT, MAX_HEIGHT = 0.03, 0.10
BLOCK = 10                        # cells per step block, 50 cm
TEST_START = 1_000_000            # test seeds live above this, training seeds below


def split(n_train=8, n_test=100):
    """Training and test seeds. Training sets are nested: split(4) is inside split(8)."""
    if n_train > TEST_START:
        raise ValueError(f"n_train must be at most {TEST_START}")
    return list(range(n_train)), list(range(TEST_START, TEST_START + n_test))


def _hills(rng, x, y):
    h = np.zeros_like(x)
    for _ in range(12):
        k, a, phase = rng.uniform(1.5, 7), *rng.uniform(0, 2 * np.pi, 2)
        h += np.sin(k * (np.cos(a) * x + np.sin(a) * y) + phase)
    return h


def _steps(rng, x, y):
    blocks = rng.random((N // BLOCK + 1,) * 2)
    return np.kron(blocks, np.ones((BLOCK, BLOCK)))[:N, :N]


def make_level(seed, goal_dist=1.5):
    """Return (heights, goal_xy). Even seeds are hills and odd seeds are steps, so
    every training set of two or more has both."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(-HALF, HALF, N)
    x, y = np.meshgrid(axis, axis)
    h = (_steps if seed % 2 else _hills)(rng, x, y)
    h = (h - h.min()) / np.ptp(h)

    # Flatten the start, blending back to full terrain by 80 cm out.
    blend = np.clip((np.hypot(x, y) - 0.45) / 0.35, 0, 1)
    h = h * blend + h.mean() * (1 - blend)
    h = (h - h.min()) / np.ptp(h) * rng.uniform(MIN_HEIGHT, MAX_HEIGHT)

    angle = rng.uniform(0, 2 * np.pi)
    return h, goal_dist * np.array([np.cos(angle), np.sin(angle)])


def ground_height(heights, x, y):
    """Height at the nearest grid point. Points outside the arena read its edge."""
    col = np.clip(np.rint((np.asarray(x) + HALF) / CELL), 0, N - 1).astype(int)
    row = np.clip(np.rint((np.asarray(y) + HALF) / CELL), 0, N - 1).astype(int)
    return heights[row, col]
