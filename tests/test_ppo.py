import numpy as np
import torch

from ppo import Policy, advantages, train


def test_advantages_by_hand():
    # Two steps then the goal; value 0.5 everywhere. gamma = 0.9, lam = 1.
    r = torch.tensor([[0.0], [0.0], [1.0]])
    v = torch.full((3, 1), 0.5)
    end = torch.tensor([[False], [False], [True]])
    adv = advantages(r, v, v, end, end, 0.9, 1.0).flatten()
    assert torch.allclose(adv, torch.tensor([0.81 - 0.5, 0.9 - 0.5, 1 - 0.5]))
    # Running out of time is not failure: the value of the last state still counts.
    timed_out = advantages(r * 0, v, v, end & False, end, 0.9, 1.0).flatten()
    assert torch.allclose(timed_out[-1], torch.tensor(0.9 * 0.5 - 0.5))


class Walk:
    """A dot on a line must reach +1 or -1, whichever it is told. Reward only on arrival."""

    def __init__(self, n, rng):
        self.n, self.rng = n, rng
        self.x, self.goal, self.t = np.zeros(n), rng.choice([-1.0, 1.0], n), np.zeros(n)

    def observe(self):
        return np.stack([self.x, self.goal], 1)

    def step(self, action):
        self.x = self.x + 0.2 * np.clip(action[:, 0], -1, 1)
        self.t += 1
        reached = np.abs(self.x - self.goal) < 0.15
        truncated = (self.t >= 20) & ~reached
        last, done = self.observe(), reached | truncated
        self.x, self.t = np.where(done, 0, self.x), np.where(done, 0, self.t)
        self.goal = np.where(done, self.rng.choice([-1.0, 1.0], self.n), self.goal)
        return self.observe(), reached.astype(np.float32), reached, truncated, last


def test_learns_a_sparse_goal_task():
    torch.manual_seed(0)
    policy, log = Policy(2, 1), []
    updates = train(Walk(128, np.random.default_rng(0)), policy, 128 * 64 * 25, 0,
                    lambda steps, finished, reached: log.append(reached / finished), minibatch=1024)
    assert log[0] < 0.6
    assert log[-1] > 0.95
    assert updates == 25 * 5 * 8  # the same number every batch, whatever happens
