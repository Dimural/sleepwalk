"""Pose the creature directly from a trajectory and render. No physics step:
mj_forward resolves kinematics only, so impossible configurations are shown
exactly as the model predicted them."""
import os, sys, argparse
if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless; other platforms use their default
import mujoco, numpy as np, imageio
from dream import dream

def render(model_path, traj, camera="track", hw=(400, 520)):
    m = mujoco.MjModel.from_xml_path(model_path)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, *hw)
    frames = []
    for q in traj:
        d.qpos[:] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=camera)
        frames.append(r.render())
    return frames

def grid(strips):
    n = len(strips[0])
    return [np.vstack([np.hstack([strips[0][i], strips[1][i]]),
                       np.hstack([strips[2][i], strips[3][i]])]) for i in range(n)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help=".npy of qpos, shape (T, nq)")
    ap.add_argument("--model", default="assets/creature.xml")
    ap.add_argument("--out", default="out/dream_dial.mp4")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.35, 0.7, 1.0])
    a = ap.parse_args()
    real = np.load(a.traj)
    strips = [render(a.model, dream(real, w, np.random.default_rng(7))) for w in a.levels]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    imageio.mimsave(a.out, grid(strips) if len(strips) == 4 else strips[0], fps=30, quality=8)
    print("wrote", a.out)
