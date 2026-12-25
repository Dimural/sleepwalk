"""Dreams: imagined practice in the world model, with a dial for weirdness.

DreamEnv looks like VecEnv, so the same learner practises in either. The dial `w` is how
often something weird happens to the body: never at 0, about 2.5 times per half-second
dream at 1. Which weird thing happens is always an even draw, so turning the dial up
never changes the mix, only the amount.
"""
import numpy as np

from env import GOAL_RADIUS, observe
from terrain import HALF, ground_height
from world import quat_mul

LENGTH = 25           # decisions, half a second: as far as the world model is reliable
RATE = 0.1            # chance of a weird event per decision at w = 1
LEGS = np.array([[10, 11], [12, 13], [14, 15], [16, 17]])  # hip and knee, as columns of q


def drift(q, v, rng, memory):
    """Every joint slips to a slightly wrong angle, past its limits if need be."""
    q[:, 7:] += rng.normal(0, 0.35, (len(q), 11))
    return q, v


def limb_swap(q, v, rng, memory):
    """Two legs trade places: a plausible body moving the wrong limb."""
    a, b = rng.permuted(np.tile(np.arange(4), (len(q), 1)), axis=1)[:, :2].T
    row = np.arange(len(q))[:, None]
    for array, legs in ((q, LEGS), (v, LEGS - 1)):  # velocities have one column fewer
        array[row, legs[a]], array[row, legs[b]] = array[row, legs[b]].copy(), array[row, legs[a]].copy()
    return q, v


def splice(q, v, rng, memory):
    """Cut to an unrelated remembered moment, as dreams change scene without warning."""
    pick = rng.integers(0, len(memory[0]), len(q))
    return memory[0][pick].copy(), memory[1][pick].copy()


def unmoored(q, v, rng, memory):
    """The body lifts and tumbles as if gravity had let go."""
    half = rng.normal(0, 0.25, (len(q), 3))
    size = np.linalg.norm(half, axis=1, keepdims=True)
    q[:, 3:7] = quat_mul(q[:, 3:7], np.concatenate([np.cos(size), half * np.sinc(size / np.pi)], 1))
    q[:, 2] += rng.uniform(0, 0.1, len(q))
    v[:, :3] += rng.normal(0, 0.5, (len(q), 3))
    return q, v


WEIRD = (drift, limb_swap, splice, unmoored)


class DreamEnv:
    """Many dreams at once. `memory` is (q, v, level) from real experience on `heights`.

    random_start: begin in random poses instead of remembered moments.
    """

    def __init__(self, world, heights, direction, memory, n, rng, w=0.0, random_start=False,
                 weird=WEIRD, near=0.3, far=1.5):
        self.world, self.heights, self.memory, self.n, self.rng = world, heights, memory, n, rng
        self.directions, self.w, self.random_start, self.weird = direction, w, random_start, weird
        self.near, self.far = near, far
        self.fastest = 1.5 * np.abs(memory[1]).max(0)
        self.q, self.v = np.zeros((n, 18)), np.zeros((n, 17))
        self.goal, self.level, self.steps = np.zeros((n, 2)), np.zeros(n, int), np.zeros(n, int)
        self.events = 0
        self.reset(np.ones(n, bool))

    def reset(self, which):
        left = np.flatnonzero(which)
        while len(left):  # draw again wherever a dream would begin on its goal
            k = len(left)
            pick = self.rng.integers(0, len(self.memory[0]), k)
            self.q[left], self.v[left], self.level[left] = (m[pick] for m in self.memory)
            if self.random_start:
                self.q[left], self.v[left] = self.random_states(self.level[left])
            dist = self.rng.uniform(self.near, self.far, (k, 1))
            self.goal[left] = self.directions[self.level[left]] * dist
            left = left[self.on_goal(self.q[left], self.goal[left])]
        self.steps[which] = 0

    def random_states(self, level):
        """Any pose, anywhere near the start, facing any way."""
        k, rng = len(level), self.rng
        q, v = np.zeros((k, 18)), np.zeros((k, 17))
        q[:, :2] = rng.uniform(-1.5, 1.5, (k, 2))
        q[:, 2] = ground_height(self.heights, q[:, 0], q[:, 1], (level,)) + rng.uniform(0.1, 0.3, k)
        q[:, 3:7] = rng.normal(size=(k, 4))
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        low, high = self.memory[0][:, 7:].min(0), self.memory[0][:, 7:].max(0)
        q[:, 7:] = rng.uniform(low, high, (k, 11))
        v[:] = rng.normal(0, 1, (k, 17)) * self.memory[1].std(0)
        return q, v

    @staticmethod
    def on_goal(q, goal):
        return np.linalg.norm(goal - q[:, :2], axis=1) < GOAL_RADIUS

    def disturb(self):
        """Let something weird happen to a few bodies."""
        hit = np.flatnonzero(self.rng.random(self.n) < self.w * RATE)
        kind = self.rng.integers(0, len(self.weird), len(hit))
        for i, change in enumerate(self.weird):
            rows = hit[kind == i]
            if len(rows):
                q, v = change(self.q[rows].copy(), self.v[rows].copy(), self.rng, self.memory)
                fair = ~self.on_goal(q, self.goal[rows])  # weirdness never delivers a body to its goal
                self.q[rows[fair]], self.v[rows[fair]] = q[fair], v[fair]
                self.events += fair.sum()

    def observe(self):
        return observe(self.q, self.v, self.goal, self.heights, self.level)

    def step(self, action):
        """The same five results as VecEnv.step."""
        self.q, self.v = self.world.step(self.q, self.v, action, self.heights, self.level)
        self.v = np.clip(self.v, -self.fastest, self.fastest)  # a runaway prediction must not feed itself
        self.steps += 1
        reached = self.on_goal(self.q, self.goal)
        terminated = reached | (np.abs(self.q[:, :2]).max(1) > HALF)
        truncated = (self.steps >= LENGTH) & ~terminated
        if self.w > 0:
            q, v = self.q.copy(), self.v.copy()
            self.disturb()
            self.q[terminated], self.v[terminated] = q[terminated], v[terminated]
        last = self.observe()
        done = terminated | truncated
        if done.any():
            self.reset(done)
            return self.observe(), reached.astype(np.float32), terminated, truncated, last
        return last, reached.astype(np.float32), terminated, truncated, last
