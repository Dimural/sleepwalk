"""One level as a task: walk to the goal, reward 1 for arriving and 0 otherwise."""
from pathlib import Path

import mujoco
import numpy as np

from terrain import HALF, MAX_HEIGHT, N, ground_height, make_level

CREATURE = Path(__file__).parent.parent / "assets" / "creature.xml"
SUBSTEPS = 4          # 5 ms physics, so 50 decisions per second
MAX_STEPS = 500       # 10 s
GOAL_RADIUS = 0.20
STAND_HEIGHT = 0.19
LOW_RGB, HIGH_RGB = np.array([25, 30, 60]), np.array([235, 200, 160])
# Ground is sensed on this grid around the torso, metres ahead and to the left.
AHEAD, LEFT = [g.ravel() for g in np.meshgrid(np.arange(-2, 5) * 0.1, np.arange(-2, 3) * 0.1)]


def build_model(heights, goal):
    """The creature from creature.xml, with its flat floor replaced by the terrain."""
    spec = mujoco.MjSpec.from_file(str(CREATURE))
    spec.delete(spec.geom("floor"))
    top = heights.max()
    spec.add_hfield(name="terrain", size=[HALF, HALF, top, 0.1], nrow=N, ncol=N,
                    userdata=(heights / top).ravel())
    # Colour the ground by height, dark low and pale high, or the shape is invisible.
    shade = (heights / MAX_HEIGHT)[..., None]
    rgb = np.uint8(LOW_RGB + shade * (HIGH_RGB - LOW_RGB))
    texture = spec.add_texture(name="heights", type=mujoco.mjtTexture.mjTEXTURE_2D,
                               width=N, height=N, nchannel=3)
    texture.data = rgb[::-1].tobytes()  # images start at the top row, +y
    material = spec.add_material(name="heights")
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "heights"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                            hfieldname="terrain", material="heights", conaffinity=1, condim=3)
    # A site is drawn but never collides.
    spec.worldbody.add_site(name="goal", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[*goal, ground_height(heights, *goal)],
                            size=[GOAL_RADIUS, 0.15, 0], rgba=[0.3, 0.95, 0.5, 0.45])
    return spec.compile()


class Env:
    goal_slice = slice(31, 34)  # goal direction (ahead, left) and distance

    def __init__(self, seed, goal_dist=1.5):
        if goal_dist <= GOAL_RADIUS:
            raise ValueError("the goal must start outside the goal radius")
        self.heights, self.goal = make_level(seed, goal_dist)
        self.model = build_model(self.heights, self.goal)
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
        mujoco.mj_step(self.model, self.data, SUBSTEPS)
        self.steps += 1
        xy = self.data.qpos[:2]
        reached = bool(np.linalg.norm(self.goal - xy) < GOAL_RADIUS)
        left_arena = bool(abs(xy).max() > HALF)
        terminated = reached or left_arena
        return self.observe(), float(reached), terminated, self.steps >= MAX_STEPS and not terminated

    def observe(self):
        """What the agent senses. Everything is relative to its own body, so its
        absolute position never appears."""
        q, v = self.data.qpos, self.data.qvel
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, q[3:7])
        rot = rot.reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        gx, gy = self.goal - q[:2]
        dist = np.hypot(gx, gy)
        ground = ground_height(self.heights, q[0] + c * AHEAD - s * LEFT, q[1] + s * AHEAD + c * LEFT)
        return np.concatenate([
            q[7:], v[6:],                      # joint angles and velocities (22)
            rot[2], rot.T @ v[:3], v[3:6],     # up direction, velocity and spin in body frame (9)
            np.array([c * gx + s * gy, -s * gx + c * gy, dist * dist]) / max(dist, 1e-6),  # (3)
            ground - q[2],                     # ground heights relative to the torso (35)
        ])
