import numpy as np
import pytest
import torch

import dream
from dream import LENGTH, RATE, WEIRD, DreamEnv
from env import GOAL_RADIUS, VecEnv
from ppo import Policy, train
from world import WorldModel


@pytest.fixture(scope="module")
def past():
    """A little real experience, and an untrained world model."""
    env, rng, rows = VecEnv([0, 1, 2, 3], 64, np.random.default_rng(0)), np.random.default_rng(1), []
    for _ in range(80):
        rows.append((env.q.copy(), env.v.copy(), env.level.copy()))
        env.step(rng.normal(0, 1, (64, 11)))
    torch.manual_seed(0)
    world = WorldModel(width=32)
    world.out_std[:] = 0.01
    return world, env.heights, env.direction[:4], tuple(np.concatenate(a) for a in zip(*rows))


def test_no_weirdness_is_faithful_replay(past):
    world, heights, _, memory = past
    env = DreamEnv(*past, 256, np.random.default_rng(0), w=0.0)
    for _ in range(LENGTH - 1):
        q, v, goal, level, steps = env.q.copy(), env.v.copy(), env.goal.copy(), env.level.copy(), env.steps.copy()
        action = np.random.default_rng(0).normal(size=(256, 11))
        env.step(action)
        same = env.steps == steps + 1  # not restarted
        expected = world.step(q, v, action, heights, level)
        assert np.allclose(env.q[same], expected[0][same])
    assert env.events == 0


def test_dial_changes_how_often_not_what(past):
    rates, mixes = [], []
    for w in (0.25, 0.5, 1.0):
        counts = np.zeros(4)
        def counted(i):
            def f(q, v, rng, memory):
                counts[i] += len(q)
                return WEIRD[i](q, v, rng, memory)
            return f
        env = DreamEnv(*past, 1000, np.random.default_rng(0), w=w, weird=[counted(i) for i in range(4)])
        for _ in range(60):
            env.disturb()
        rates.append(counts.sum() / 60_000), mixes.append(counts / counts.sum())
    assert np.allclose(rates, np.array([0.25, 0.5, 1.0]) * RATE, rtol=0.1)
    assert np.allclose(mixes, 0.25, atol=0.04)


@pytest.mark.parametrize("change", WEIRD)
def test_each_weird_event_changes_the_body_but_keeps_it_valid(past, change):
    q, v, _ = (m[2000:3000] for m in past[3])
    q2, v2 = change(q.copy(), v.copy(), np.random.default_rng(0), past[3])
    assert np.isfinite(q2).all() and np.isfinite(v2).all()
    assert (np.abs(q2 - q).max(1) > 1e-6).mean() > 0.95
    assert np.allclose(np.linalg.norm(q2[:, 3:7], axis=1), 1)
    if change is dream.limb_swap:  # the same angles, on different legs
        assert np.allclose(np.sort(q2[:, 10:], 1), np.sort(q[:, 10:], 1))
        assert np.allclose(q2[:, :10], q[:, :10])


@pytest.mark.parametrize("options", [dict(w=1.0), dict(random_start=True)])
def test_weirdness_and_random_starts_never_give_away_the_goal(past, options):
    env = DreamEnv(*past, 2000, np.random.default_rng(0), **options)
    for _ in range(40):
        assert (np.linalg.norm(env.goal - env.q[:, :2], axis=1) >= GOAL_RADIUS).all()
        env.disturb()
        env.reset(np.random.default_rng(0).random(2000) < 0.1)


def test_every_condition_makes_the_same_number_of_updates(past):
    made = []
    for env in (VecEnv([0, 1, 2, 3], 64, np.random.default_rng(0), near=0.3),
                DreamEnv(*past, 64, np.random.default_rng(0)),
                DreamEnv(*past, 64, np.random.default_rng(0), w=1.0),
                DreamEnv(*past, 64, np.random.default_rng(0), random_start=True)):
        made.append(train(env, Policy(69, 11), 64 * 64 * 3, 0, lambda *_: None, minibatch=1024))
    assert made == [3 * 5 * 4] * 4
