# Do weird dreams help an agent generalize?

Testing whether an offline "dream" phase reduces overfitting in RL — and
specifically whether the *weirdness* of the dream matters, or whether any
offline imagination does the same job.

## The question

Hoel's Overfitted Brain hypothesis says dreams exist to prevent the brain
overfitting to its daily training set, and that their strangeness is the
functional part. That is a falsifiable ML claim. We test it on an embodied
agent in continuous control.

## Setup

- **Body**: an original 11-joint creature in MuJoCo (`assets/creature.xml`)
- **Overfitting by design**: train on a handful of terrains, test on many unseen ones
- **Metric**: generalization gap = train reward − held-out reward
- **Dial**: six weirdness levels from faithful replay to incoherence,
  with total gradient steps held constant across all conditions
- **Prediction under test**: a U-curve, with an optimum at moderate weirdness

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/render_dream.py --traj data/example_traj.npy
```

On macOS, delete or ignore the `MUJOCO_GL=egl` line in `render_dream.py` —
that is Linux-headless only and the default backend works natively.

## Disk use

Deps land around **500–700 MB** on Apple Silicon (torch there is the arm64
CPU/MPS wheel with no CUDA payload). Keep this repo **out of iCloud-synced
folders** — `~/Desktop` and `~/Documents` sync by default if iCloud Drive is
on. Put it in `~/dev/` instead. `.gitignore` already excludes checkpoints,
videos, buffers and the venv; keep it that way or the repo will balloon.

## Status

- [x] Creature model, renders headless
- [x] Dream render proven: pose from trajectory, `mj_forward` only, no physics
- [x] Weirdness dial (`src/dream.py`)
- [ ] Terrain generator + train/test split
- [ ] Policy training (sparse reward — see notes/paper_notes.md for why)
- [ ] World model
- [ ] Sleep phase + the sweep
