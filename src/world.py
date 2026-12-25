"""World model: predict the next body state from the current one, the action and the
ground nearby. Chained together, predictions make an imagined rollout.

Everything is predicted relative to the creature's own heading, so the model cannot
learn a level by its coordinates.
"""
import numpy as np
import torch
from torch import nn

from env import observe

GOAL = slice(31, 34)  # sensed, but it has no effect on how a body moves


def turn(yaw, xy, back=False):
    """Rotate world vectors into the heading frame, or back out of it."""
    c, s = np.cos(yaw), np.sin(yaw) * (-1 if back else 1)
    x, y = xy[:, 0], xy[:, 1]
    return np.stack([c * x + s * y, c * y - s * x], 1)


def yaw_of(quat):
    w, x, y, z = quat.T
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def quat_mul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def features(q, v, action, heights, level):
    sensed = observe(q, v, q[:, :2] + 1.0, heights, level)
    return np.concatenate([np.delete(sensed, GOAL, axis=1), np.clip(action, -1, 1)], 1).astype(np.float32)


def change(q, v, q2, v2):
    """The step from one state to the next as 34 numbers the network can predict."""
    yaw = yaw_of(q[:, 3:7])
    spin = quat_mul(q[:, 3:7] * [1, -1, -1, -1], q2[:, 3:7])
    spin = spin * np.where(spin[:, :1] < 0, -1, 1)
    size = np.linalg.norm(spin[:, 1:], axis=1, keepdims=True)
    rotation = spin[:, 1:] * np.where(size > 1e-9, 2 * np.arctan2(size, spin[:, :1]) / np.maximum(size, 1e-9), 2)
    return np.concatenate([turn(yaw, q2[:, :2] - q[:, :2]), q2[:, 2:3] - q[:, 2:3], rotation, q2[:, 7:] - q[:, 7:],
                           turn(yaw, v2[:, :2] - v[:, :2]), v2[:, 2:] - v[:, 2:]], 1).astype(np.float32)


def apply_change(q, v, d):
    """Undo change(): the next state from the current one and the 34 numbers."""
    d, yaw = d.astype(np.float64), yaw_of(q[:, 3:7])
    size = np.linalg.norm(d[:, 3:6], axis=1, keepdims=True)
    spin = np.concatenate([np.cos(size / 2), d[:, 3:6] * np.where(size > 1e-9, np.sin(size / 2) / np.maximum(size, 1e-9), 0.5)], 1)
    quat = quat_mul(q[:, 3:7], spin)
    q2 = np.concatenate([q[:, :2] + turn(yaw, d[:, :2], back=True), q[:, 2:3] + d[:, 2:3],
                         quat / np.linalg.norm(quat, axis=1, keepdims=True), q[:, 7:] + d[:, 6:17]], 1)
    v2 = np.concatenate([v[:, :2] + turn(yaw, d[:, 17:19], back=True), v[:, 2:] + d[:, 19:]], 1)
    return q2, v2


class WorldModel(nn.Module):
    def __init__(self, n_in=77, n_out=34, width=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_out))
        for name, size in (("in_mean", n_in), ("in_std", n_in), ("out_mean", n_out), ("out_std", n_out)):
            self.register_buffer(name, torch.zeros(size) if "mean" in name else torch.ones(size))

    def forward(self, x):
        return self.net(((x - self.in_mean) / self.in_std).clamp(-8, 8))

    @torch.no_grad()
    def step(self, q, v, action, heights, level):
        x = torch.as_tensor(features(q, v, action, heights, level), device=self.in_mean.device)
        return apply_change(q, v, (self(x) * self.out_std + self.out_mean).cpu().numpy())


def fit(model, x, y, updates, batch=4096, lr=1e-3, seed=0, report=None):
    """Train on one-step predictions. x and y are arrays of features and changes."""
    torch.manual_seed(seed)
    device = model.in_mean.device
    x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    model.in_mean[:], model.in_std[:] = x.mean(0), x.std(0) + 1e-4
    model.out_mean[:], model.out_std[:] = y.mean(0), y.std(0) + 1e-6
    y = (y - model.out_mean) / model.out_std
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)
    for i in range(updates):
        pick = torch.randint(len(x), (batch,), device=device)
        loss = nn.functional.smooth_l1_loss(model(x[pick]), y[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if report and (i + 1) % (updates // 5) == 0:
            report(i + 1, loss.item())
    return model
