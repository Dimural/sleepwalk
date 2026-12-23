import numpy as np
import pytest

from terrain import CELL, HALF, MAX_HEIGHT, MIN_HEIGHT, N, ground_height, make_level, split

TRAIN, TEST = split()


def test_same_seed_same_level_and_different_seeds_differ():
    levels = [make_level(s) for s in TRAIN + TEST]
    for s, (h, goal) in zip(TRAIN + TEST, levels):
        h2, goal2 = make_level(s)
        assert np.array_equal(h, h2) and np.array_equal(goal, goal2)
    assert len({h.tobytes() for h, _ in levels}) == len(levels)
    assert len({g.tobytes() for _, g in levels}) == len(levels)


def test_split_is_disjoint_and_nested():
    assert (len(TRAIN), len(TEST)) == (8, 100)
    assert not set(TRAIN) & set(TEST)
    assert split(4)[0] == split(16)[0][:4]
    with pytest.raises(ValueError):
        split(n_train=1_000_001)


def test_both_sets_mix_hills_and_steps():
    # Steps are flat inside a block, so most neighbouring cells are exactly equal.
    flat = lambda s: np.mean(np.diff(make_level(s)[0], axis=1) == 0) > 0.5
    for seeds in (TRAIN[:2], TRAIN, TEST):
        assert np.mean([flat(s) for s in seeds]) == 0.5


def test_heights_start_pad_and_goal():
    mid = N // 2
    for s in TRAIN + TEST:
        h, goal = make_level(s)
        assert h.shape == (N, N) and h.min() == 0
        assert MIN_HEIGHT <= h.max() <= MAX_HEIGHT
        pad = h[mid - 6:mid + 7, mid - 6:mid + 7]  # 60 cm square under the creature
        assert np.ptp(pad) < 1e-9
        assert np.linalg.norm(goal) == pytest.approx(1.5)
    assert np.linalg.norm(make_level(0, goal_dist=0.4)[1]) == pytest.approx(0.4)


def test_ground_height_reads_x_as_column_and_clamps_outside():
    h = np.zeros((N, N))
    h[10, 70] = 1.0
    assert ground_height(h, 70 * CELL - HALF, 10 * CELL - HALF) == 1.0
    assert ground_height(h, 10 * CELL - HALF, 70 * CELL - HALF) == 0.0
    assert ground_height(h, 99.0, -99.0) == h[0, -1]
