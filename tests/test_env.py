import mujoco
import numpy as np
import pytest

from env import GOAL_RADIUS, MAX_STEPS, Env, VecEnv
from terrain import HALF, ground_height, split

ZERO = np.zeros(11)


def fresh(seed=0, **kw):
    env = Env(seed, **kw)
    env.reset(np.random.default_rng(0))
    return env


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_physics_surface_matches_the_height_grid(seed):
    env = fresh(seed)
    env.data.qpos[2] = 50  # lift the creature out of the way of the rays
    mujoco.mj_forward(env.model, env.data)
    errors = []
    for x, y in np.random.default_rng(3).uniform(-HALF * 0.95, HALF * 0.95, (300, 2)):
        hit = mujoco.mj_ray(env.model, env.data, np.array([x, y, 5.0]),
                            np.array([0.0, 0, -1]), None, 1, -1, np.zeros(1, np.int32))
        errors.append(abs(5 - hit - ground_height(env.heights, x, y)))
    # Off-grid points and block edges differ a little; a flipped axis would not be a little.
    assert np.median(errors) < 0.005


def test_creature_stands_after_reset():
    for seed in (0, 1, 2, 3):
        env = fresh(seed)
        for _ in range(100):
            env.step(ZERO)
        x, y, z = env.data.qpos[:3]
        assert z - ground_height(env.heights, x, y) == pytest.approx(0.18, abs=0.02)
        assert abs(env.data.qvel).max() < 0.5


def test_reward_only_inside_the_goal_and_it_ends_the_episode():
    env = fresh()
    for dist, expected in [(1.0, 0), (GOAL_RADIUS + 0.05, 0), (GOAL_RADIUS - 0.05, 1)]:
        env.reset(np.random.default_rng(0))
        env.data.qpos[:2] = env.goal * (1 - dist / np.linalg.norm(env.goal))
        env.data.qpos[2] += 0.1
        _, reward, terminated, truncated = env.step(ZERO)
        assert (reward, terminated, truncated) == (expected, bool(expected), False)


def test_time_limit_and_leaving_the_arena():
    env = fresh()
    ends = [env.step(ZERO)[1:] for _ in range(MAX_STEPS)]
    assert ends[-1] == (0.0, False, True)
    assert all(e == (0.0, False, False) for e in ends[:-1])
    env.reset(np.random.default_rng(0))
    env.data.qpos[0] = HALF + 0.1
    assert env.step(ZERO)[1:] == (0.0, True, False)


def test_goal_closer_than_the_goal_radius_is_rejected():
    with pytest.raises(ValueError):
        Env(0, goal_dist=GOAL_RADIUS)


def test_observation_does_not_reveal_absolute_position():
    env = fresh()
    env.heights = np.zeros_like(env.heights)
    before = env.observe()
    env.data.qpos[:2] += [0.7, -0.4]
    env.goal = env.goal + [0.7, -0.4]
    assert np.allclose(before, env.observe())


def test_goal_direction_follows_heading():
    env = fresh()
    env.data.qpos[3:7] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # face +y
    env.goal = env.data.qpos[:2] + [-0.5, 1.0]  # 1 m ahead, 0.5 m to its left
    assert np.allclose(env.observe()[env.goal_slice], [1 / 1.25**0.5, 0.5 / 1.25**0.5, 1.25**0.5])


@pytest.mark.parametrize("seeds", split(), ids=["train", "test"])
def test_30s_of_random_movement_has_no_physics_errors(seeds):
    for seed in seeds:
        env, rng = Env(seed), np.random.default_rng(seed)
        for _ in range(3):  # three full 10 s episodes
            env.reset(rng)
            for _ in range(MAX_STEPS):
                obs, *_ = env.step(rng.uniform(-1, 1, 11))
                assert np.isfinite(obs).all() and abs(obs).max() < 200
            assert sum(w.number for w in env.data.warning) == 0


def test_many_at_once_matches_one_at_a_time():
    vec = VecEnv([0, 1, 2, 3], 8, np.random.default_rng(5))
    start = vec.state.copy()
    singles = [Env(i % 4) for i in range(8)]
    for i, env in enumerate(singles):
        env.reset(np.random.default_rng(0))
        env.data.qpos[:], env.data.qvel[:] = start[i, 1:19], start[i, 19:36]
    rng = np.random.default_rng(6)
    for t in range(MAX_STEPS):
        actions = rng.uniform(-1, 1, (8, 11))
        _, reward, terminated, truncated, last = vec.step(actions)
        for i, env in enumerate(singles):
            obs, r, term, trunc = env.step(actions[i])
            assert np.allclose(obs, last[i], rtol=0, atol=1e-12)  # rounding differs in batches
            if not (term or trunc):
                assert np.array_equal(env.data.qpos, vec.q[i])  # the motion must not
            assert (r, term, trunc) == (reward[i], terminated[i], truncated[i])
        if terminated.any() or truncated.any():
            break
    assert t > 100
    if t == MAX_STEPS - 1:
        assert truncated.all() and (vec.steps == 0).all()
