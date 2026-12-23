import numpy as np
import pytest

from terrain import BIOMES, CELL, HALF, N, biome, ground_height, make_level, split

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


def test_both_sets_have_every_biome_equally():
    for seeds in (TRAIN[:4], TRAIN, TEST):
        names = [biome(s) for s in seeds]
        assert {names.count(b) for b in BIOMES} == {len(seeds) // 4}


def test_heights_start_pad_and_goal():
    mid = N // 2
    for s in TRAIN + TEST:
        h, goal = make_level(s)
        assert h.shape == (N, N) and h.min() == 0
        # Rough, but no step taller than the creature's 12 cm belly clearance.
        rise = max(np.ptp(h[i:i + 5, j:j + 5]) for i in range(0, N - 4, 2) for j in range(0, N - 4, 2))
        assert 0.03 < rise < 0.12
        pad = h[mid - 11:mid + 12, mid - 11:mid + 12]  # 55 cm square under the creature
        assert np.ptp(pad) < 1e-9
        assert np.linalg.norm(goal) == pytest.approx(1.5)
    assert np.linalg.norm(make_level(0, goal_dist=0.4)[1]) == pytest.approx(0.4)


def test_ground_height_reads_x_as_column_and_clamps_outside():
    h = np.zeros((N, N))
    h[10, 70] = 1.0
    assert ground_height(h, 70 * CELL - HALF, 10 * CELL - HALF) == 1.0
    assert ground_height(h, 10 * CELL - HALF, 70 * CELL - HALF) == 0.0
    assert ground_height(h, 99.0, -99.0) == h[0, -1]
