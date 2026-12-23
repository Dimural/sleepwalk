"""Weirdness dial: augmentations on joint-space trajectories.

The Franceschelli et al. (2024) augmentations (DeepDream, value
diversification) need gradient ascent through a CNN encoder/decoder on
pixel observations. We work in joint space, so none of them port over.
These are defined from scratch and are kinematically meaningful.

A trajectory is (T, nq) of MuJoCo qpos:
  [0:3]  root position
  [3:7]  root quaternion
  [7:]   hinge joints
"""
import numpy as np

ROOT_POS, ROOT_QUAT, HINGE = slice(0, 3), slice(3, 7), slice(7, None)


def _smooth_noise(rng, T, n, width=9):
    z = rng.normal(0, 1, (T, n))
    k = np.ones(width) / width
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, z)


def drift(q, w, rng, scale=1.6):
    """Smooth low-frequency wander on the hinges. The gentlest augmentation."""
    q = q.copy()
    q[:, HINGE] += w * scale * _smooth_noise(rng, len(q), q[:, HINGE].shape[1])
    return q


def limb_swap(q, w, rng, pairs=((10, 12), (16, 18))):
    """Swap the roles of two limbs. Structured, not noise: the body still moves
    plausibly, it just moves the *wrong limb*. Closest thing to dream logic."""
    if w <= 0.33:
        return q
    q = q.copy()
    (a0, a1), (b0, b1) = pairs
    tmp = q[:, a0:a1].copy()
    q[:, a0:a1], q[:, b0:b1] = q[:, b0:b1], tmp
    return q


def temporal_splice(q, w, rng):
    """Cut mid-trajectory and continue from an unrelated moment, the way a dream
    changes scene without transition."""
    if w <= 0.55:
        return q
    q, T = q.copy(), len(q)
    cut, src = T // 2, int(rng.integers(0, T))
    q[cut:] = np.roll(q, -src, axis=0)[: T - cut]
    return q


def unmoored(q, w, rng, bob=0.12, tumble=0.35):
    """Let the body float and tumble free of gravity."""
    q = q.copy()
    q[:, 2] += w * bob * np.sin(np.linspace(0, 7, len(q)))
    quat = q[:, ROOT_QUAT] + w * tumble * rng.normal(0, 1, (len(q), 4))
    q[:, ROOT_QUAT] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return q


PIPELINE = (drift, limb_swap, temporal_splice, unmoored)


def dream(trajectory, weirdness, rng=None, pipeline=PIPELINE):
    """Apply the full dial. weirdness=0 returns faithful replay."""
    rng = rng or np.random.default_rng()
    q = np.asarray(trajectory, dtype=np.float64)
    for fn in pipeline:
        q = fn(q, weirdness, rng)
    return q
