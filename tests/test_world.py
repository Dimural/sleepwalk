import numpy as np
import torch

from env import VecEnv
from world import WorldModel, apply_change, change, features, fit


def steps(n_steps, n=64):
    env, rng, out = VecEnv([0, 1, 2, 3], n, np.random.default_rng(0)), np.random.default_rng(1), []
    for _ in range(n_steps):
        q, v, action = env.q.copy(), env.v.copy(), rng.normal(0, 1, (n, 11))
        env.step(action)
        out.append((q, v, action, env.last_state[:, 1:19], env.last_state[:, 19:36], env.level))
    return env.heights, [np.concatenate(a) for a in zip(*out)]


def test_change_can_be_undone():
    _, (q, v, _, q2, v2, _) = steps(60)
    q3, v3 = apply_change(q, v, change(q, v, q2, v2))
    flip = np.sign((q2[:, 3:7] * q3[:, 3:7]).sum(1, keepdims=True))  # q and -q are the same rotation
    q3[:, 3:7] *= flip
    assert np.allclose(q3, q2, atol=1e-5) and np.allclose(v3, v2, atol=1e-4)


def test_prediction_does_not_depend_on_where_or_which_way_it_faces():
    rng = np.random.default_rng(0)
    q, v, q2, v2 = (rng.normal(size=(5, n)) for n in (18, 17, 18, 17))
    for a in (q, q2):
        a[:, 3:7] /= np.linalg.norm(a[:, 3:7], axis=1, keepdims=True)
    from world import quat_mul, turn
    half = np.full(5, 0.6)
    spin = np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], 1)
    move = lambda p: np.concatenate([turn(half * 2, p[:, :2], back=True) + [3, -1], p[:, 2:3], quat_mul(spin, p[:, 3:7]), p[:, 7:]], 1)
    push = lambda u: np.concatenate([turn(half * 2, u[:, :2], back=True), u[:, 2:]], 1)
    assert np.allclose(change(q, v, q2, v2), change(move(q), push(v), move(q2), push(v2)), atol=1e-5)


def test_model_learns_to_beat_nothing_changes():
    heights, (q, v, a, q2, v2, level) = steps(150)
    x, y = features(q, v, a, heights, level), change(q, v, q2, v2)
    cut = len(x) * 4 // 5
    torch.manual_seed(0)
    model = fit(WorldModel(width=128), x[:cut], y[:cut], 400, batch=512)
    with torch.no_grad():
        error = (model(torch.as_tensor(x[cut:])) - (torch.as_tensor(y[cut:]) - model.out_mean) / model.out_std).pow(2).mean()
    assert error < 0.6  # 1.0 is always guessing the average change
