"""One level as a task: walk to the goal, reward 1 for arriving and 0 otherwise."""
import os
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from terrain import HALF, N, ground_height, make_level, make_shape

CREATURE = Path(__file__).parent.parent / "assets" / "creature.xml"
SUBSTEPS = 4          # 5 ms physics, so 50 decisions per second
MAX_STEPS = 500       # 10 s
GOAL_RADIUS = 0.20
STAND_HEIGHT = 0.19
# Ground is sensed on this grid around the torso, metres ahead and to the left.
AHEAD, LEFT = [g.ravel() for g in np.meshgrid(np.arange(-2, 5) * 0.1, np.arange(-2, 3) * 0.1)]


def build_spec(heights, goal):
    """The creature from creature.xml, with its flat floor replaced by the terrain."""
    spec = mujoco.MjSpec.from_file(str(CREATURE))
    spec.delete(spec.geom("floor"))
    top = heights.max()
    spec.add_hfield(name="terrain", size=[HALF, HALF, top, 0.1], nrow=N, ncol=N,
                    userdata=(heights / top).ravel())
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                            hfieldname="terrain", material="gridmat", conaffinity=1, condim=3)
    # A site is drawn but never collides.
    spec.worldbody.add_site(name="goal", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[*goal, ground_height(heights, *goal) + 0.3],
                            size=[0.012, 0.3, 0], rgba=[0.75, 1, 0.85, 0.8])
    return spec


def observe(q, v, goal, heights, level):
    """What the agents sense, one row each. Everything is relative to their own bodies,
    so their absolute position never appears. `level` indexes the stack of terrains."""
    w, x, y, z = (q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)).T
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    gx, gy = (goal - q[:, :2]).T[..., None]
    dist = np.maximum(np.hypot(gx, gy), 1e-6)
    ground = ground_height(heights, q[:, :1] + c * AHEAD - s * LEFT, q[:, 1:2] + s * AHEAD + c * LEFT,
                           (level[:, None],))
    return np.concatenate([
        q[:, 7:], v[:, 6:],                    # joint angles and velocities (22)
        rot[2].T, np.einsum("jin,nj->ni", rot, v[:, :3]), v[:, 3:6],  # up, velocity, spin in body frame (9)
        (c * gx + s * gy) / dist, (c * gy - s * gx) / dist, dist,  # goal direction and distance (3)
        ground - q[:, 2:3],                    # ground heights relative to the torso (35)
    ], axis=1)


class Env:
    goal_slice = slice(31, 34)  # goal direction (ahead, left) and distance

    def __init__(self, seed, goal_dist=1.5, scenery=False):
        if goal_dist <= GOAL_RADIUS:
            raise ValueError("the goal must start outside the goal radius")
        self.heights, self.goal = make_level(seed, goal_dist)
        spec = build_spec(self.heights, self.goal)
        if scenery:  # for the camera only: slow to build and never needed in training
            from scenery import dress
            dress(spec, seed, make_shape(seed)[0], self.heights, self.goal, GOAL_RADIUS)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

    def reset(self, rng):
        """Back to the start with slightly different joint angles each time."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = ground_height(self.heights, 0, 0) + STAND_HEIGHT
        self.data.qpos[7:] = rng.uniform(-0.05, 0.05, self.model.nq - 7)
        self.steps = 0
        return self.observe()

    def step(self, action):
        """Return (observation, reward, terminated, truncated)."""
        self.data.ctrl[:] = action  # MuJoCo clips to the motors' range
        self.data.qacc_warmstart[:] = 0  # as in VecEnv, so both move identically
        mujoco.mj_step(self.model, self.data, SUBSTEPS)
        self.steps += 1
        xy = self.data.qpos[:2]
        reached = bool(np.linalg.norm(self.goal - xy) < GOAL_RADIUS)
        left_arena = bool(abs(xy).max() > HALF)
        terminated = reached or left_arena
        return self.observe(), float(reached), terminated, self.steps >= MAX_STEPS and not terminated

    def observe(self):
        return observe(self.data.qpos[None], self.data.qvel[None], self.goal[None], self.heights[None], np.zeros(1, int))[0]


class VecEnv:
    """Many creatures at once, spread over the levels and all CPU cores. Finished ones
    restart by themselves. Goals start anywhere between `near` and `far` metres away."""

    def __init__(self, seeds, n, rng, far=1.5, near=None):
        self.n, self.rng, self.far, self.near = n, rng, far, near
        envs = [Env(s) for s in seeds]
        self.level = np.arange(n) % len(seeds)
        self.models = [envs[i].model for i in self.level]
        self.heights = np.stack([e.heights for e in envs])
        self.direction = np.stack([e.goal / np.linalg.norm(e.goal) for e in envs])[self.level]
        self.start_height = ground_height(self.heights, 0, 0, (self.level,)) + STAND_HEIGHT
        self.pool = rollout.Rollout(nthread=os.cpu_count())
        self.datas = [mujoco.MjData(envs[0].model) for _ in range(os.cpu_count())]
        self.state = np.zeros((n, mujoco.mj_stateSize(envs[0].model, mujoco.mjtState.mjSTATE_FULLPHYSICS)))
        self.nq = envs[0].model.nq
        self.goal, self.steps = np.zeros((n, 2)), np.zeros(n, int)
        self.reset(np.ones(n, bool))

    # The state is time, positions, velocities.
    q = property(lambda self: self.state[:, 1:1 + self.nq])
    v = property(lambda self: self.state[:, 1 + self.nq:2 * self.nq])

    def reset(self, which):
        k = which.sum()
        self.state[which] = 0
        self.q[which, 2] = self.start_height[which]
        self.q[which, 3] = 1
        self.q[which, 7:] = self.rng.uniform(-0.05, 0.05, (k, self.nq - 7))
        dist = np.full(k, self.far) if self.near is None else self.rng.uniform(self.near, self.far, k)
        self.goal[which] = self.direction[which] * dist[:, None]
        self.steps[which] = 0

    def observe(self):
        return observe(self.q, self.v, self.goal, self.heights, self.level)

    def step(self, action):
        """Return (observation, reward, terminated, truncated, last observation). The last
        observation is the one from before any restart."""
        control = np.repeat(np.asarray(action, np.float64)[:, None], SUBSTEPS, axis=1)
        states, _ = self.pool.rollout(self.models, self.datas, self.state, control)
        self.state = states[:, -1].copy()
        self.steps += 1
        xy = self.q[:, :2]
        reached = np.linalg.norm(self.goal - xy, axis=1) < GOAL_RADIUS
        terminated = reached | (abs(xy).max(1) > HALF)
        truncated = (self.steps >= MAX_STEPS) & ~terminated
        last = self.observe()
        self.last_state = self.state.copy()  # where each creature got to, before any restart
        done = terminated | truncated
        if done.any():
            self.reset(done)
            obs = self.observe()
        else:
            obs = last
        return obs, reached.astype(np.float32), terminated, truncated, last
