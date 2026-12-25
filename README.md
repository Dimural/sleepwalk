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
python src/train.py --name walker            # 6 minutes: learn to walk
python src/show_dream.py runs/walker         # its dreams at four levels of weirdness
```

The video is written to `out/dreams.mp4`. To see the terrains, run
`python src/show_terrains.py` (about 3 minutes). To train a walker,
run `python src/train.py` (about 6 minutes). To run the tests, run `pytest`.

## Disk use

Deps land around **930 MB** on Apple Silicon (torch there is the arm64
CPU/MPS wheel with no CUDA payload). Keep this repo **out of iCloud-synced
folders** — `~/Desktop` and `~/Documents` sync by default if iCloud Drive is
on. Put it in `~/dev/` instead. `.gitignore` already excludes checkpoints,
videos, buffers and the venv; keep it that way or the repo will balloon.

## Status

The creature, the dream render, the weirdness dial, the terrains and walking work. The
world model and the sweep are still to come: see [docs/roadmap.md](docs/roadmap.md).
Background on prior work is in [docs/paper_notes.md](docs/paper_notes.md).
