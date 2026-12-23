# sleepwalk — project context

Read this before doing anything. It carries decisions already made and the
reasons behind them, so they don't get relitigated or silently reversed.

## The question

Does an offline "dream" phase reduce overfitting in an RL agent — and does the
**weirdness** of the dream matter, or would any offline imagination do the same job?

This is a test of Hoel's Overfitted Brain hypothesis (arXiv 2007.09560), which
claims dreams exist to prevent the brain overfitting to its daily experience,
and that their strangeness is the functional part. That is a falsifiable ML
claim. We test it on an embodied agent in continuous control.

**Not** a neuroscience project. We are not modelling sleep, not claiming the
agent experiences anything, and not validating against animal data. The biology
is the source of the hypothesis, nothing more.

## Prior work and why this isn't a replication

Franceschelli (2024), "Do Agents Dream of Electric Sheep?" (arXiv 2403.07979)
asks the same question on ProcGen. Full breakdown in `notes/paper_notes.md`.
**Read that file before designing experiments.** Four things it leaves open:

1. **Their own ablation undercuts them.** Random dream *starting states* with no
   transformations already improved generalization; their augmentations beat
   that by only a "very small margin." So the evidence that weirdness
   specifically helps is thin. Isolating that is the sharper question.
2. **No continuous control.** ProcGen is 2D pixel games. Nobody has run this
   on an embodied body in joint space.
3. **Two of their three augmentations can't port.** DeepDream and value
   diversification both need gradient ascent through a CNN over pixels. In
   joint space they don't exist, so ours are new by necessity.
4. **No dial.** They used fixed rates, never swept weirdness looking for an optimum.

## Decisions already made (do not quietly reverse)

- **Sparse reward, not dense.** Reward on reaching a goal only, never per unit
  of forward velocity. Franceschelli's method helped in sparse-reward envs and
  in dense ones gave little benefit and could cause catastrophic forgetting.
  Standard locomotion is dense. Building it dense walks into their known failure.
- **State-space world model, not pixels.** Predict qpos/qvel. Pixel world models
  blow the compute budget and we don't need them — the renderer gives us the
  visual for free (see below).
- **Overfitting is manufactured deliberately.** Train on a handful of terrains,
  test on many unseen ones. OpenAI found substantial overfitting below ~4000
  ProcGen levels. We starve the agent on purpose so there's a gap to close.
- **Metric is the generalization gap**: train reward − held-out reward.
- **Original creature, not a published body.** `assets/creature.xml`, 11 actuated
  joints. Fly/rodent/hand models were considered and rejected: overexposed,
  and biological fidelity is irrelevant to the question.

## The render trick (core to the demo)

Set `d.qpos` from a dreamed trajectory, call `mujoco.mj_forward` — **never
`mj_step`** — and render. That resolves kinematics without physics, so the body
is posed exactly as the model predicted, impossible configurations included.
This is why weirdness is visible rather than just a number. See `src/render_dream.py`.

## Traps that will invalidate results

- **Compute confound.** Dreaming adds gradient steps. Hold *total* updates
  constant across all conditions or the finding is just "more training helps."
  This is the single easiest way to ruin the experiment.
- **Seeds.** RL variance is large. Multiple seeds per condition, report spread,
  not single runs.
- **Easy benchmarks.** If every condition succeeds, the terrain distribution is
  too narrow to show anything.
- **Framing.** We render a learned model's predictions. Never describe the agent
  as experiencing a dream in writing, commits, or the README.

## Status

- [x] Creature model, renders headless (EGL on Linux; default backend on macOS)
- [x] Dream render proven — `out/dream_dial.mp4` shows the dial working
- [x] Weirdness dial — `src/dream.py`, four joint-space augmentations
- [ ] Terrain generator + train/test split
- [ ] Policy training (sparse reward)
- [ ] World model
- [ ] Sleep phase + the sweep
- [ ] Analysis: generalization gap vs weirdness, looking for a U-curve

Known gap: the current example trajectory is a hand-written sine gait that
doesn't actually walk (~9 cm in 260 steps). The dial demo will look far better
once a trained policy supplies a competent gait. Mechanism is proven; demo isn't.

## Environment

- macOS Apple Silicon: `pip install torch` gets the arm64 wheel, no CUDA. Deps
  total ~500–600 MB.
- `src/render_dream.py` sets `MUJOCO_GL=egl` for Linux headless. On macOS that
  line is unnecessary — remove or ignore it.
- Keep this repo **out of iCloud-synced folders** (`~/Desktop`, `~/Documents`).
- `.gitignore` excludes venv, checkpoints, videos, buffers. Keep it that way.

## Conventions

- Dream augmentations go in `src/dream.py` and take `(trajectory, w, rng)`,
  with `w=0` returning faithful replay unchanged. Keep that invariant — it's the
  control condition.
- Trajectories are `(T, nq)` arrays of qpos. Root position `[0:3]`,
  quaternion `[3:7]`, hinges `[7:]`.
