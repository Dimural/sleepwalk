# sleepwalk — project context

Read this before doing anything. It carries decisions already made and the
reasons behind them, so they don't get relitigated or silently reversed.

## Where things are

| Path | What it holds |
|---|---|
| `docs/roadmap.md` | **Start here.** Milestones and status |
| `docs/milestones/` | One file per milestone, e.g. `m1-terrains.md`. Created when it starts |
| `docs/paper_notes.md` | Prior work and what it leaves open |
| `src/dream.py` | Dreams and the weirdness dial |
| `src/sleep.py` | A night for a trained walker, in any condition |
| `src/sweep.py` | The main experiment, M6. Restartable |
| `src/show_dream.py` | Video of dreams at four dial settings, no physics |
| `src/terrain.py` | Seed to terrain and goal, train/test split |
| `src/env.py` | One level as a task (`Env`), and many at once for training (`VecEnv`) |
| `src/scenery.py` | How levels look on camera: `Env(seed, scenery=True)` and `Film`. Never affects physics |
| `src/ppo.py` | The learner. Counts its gradient updates |
| `src/train.py` | Trains a walker into `runs/`, and `Exam`, the success-rate test |
| `src/world.py`, `src/train_world.py` | World model: predicts the next body state |
| `src/show_gap.py`, `src/show_world.py` | M3 scores and plot; real beside imagined video |
| `src/show_walk.py` | Video and chart of trained walkers |
| `src/show_terrains.py` | Image and video of the levels |
| `tests/` | Run with `.venv/bin/pytest` |
| `assets/creature.xml` | The MuJoCo body |
| `out/`, `runs/`, `checkpoints/` | Generated, never committed |

## How we work

- **One milestone at a time.** Before coding, write its file in `docs/milestones/`:
  major goals in a few bullets, short spec, plan as a checklist, how we will know it
  is done. Aim for about a page. Specs do not need approval before building.
- **Every milestone ends in something visible**: a video, a plot, or a command
  Dimural can run. Show it when the milestone is finished.
- **Decide together.** Bring real choices to Dimural with a recommendation and the
  reason. Settled ones go under "Decisions already made" below.
- **Test thoroughly.** New logic gets a test. Run the tests and the real command
  before calling anything done, and report failures as they are.
- **Commit often**, in small working steps.
- **Keep docs current in the same commit as the change.** Status lives only in the
  roadmap. Trim what is out of date.
- **Subagents sparingly**, because they burn tokens. Any that edit files each get
  their own git worktree.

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
asks the same question on ProcGen. Full breakdown in `docs/paper_notes.md`.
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
  Always report held-out reward beside it: a night that ruins the walker everywhere
  also shrinks the gap (seen in the M5 pilot).
- **Original creature, not a published body.** `assets/creature.xml`, 11 actuated
  joints. Fly/rodent/hand models were considered and rejected: overexposed,
  and biological fidelity is irrelevant to the question.
- **A level is a terrain plus its goal, both fixed by one seed**, so training levels
  can be memorized. M5 and M6 train on 4 levels, where
  M3 found the largest gap. Terrain comes in four biomes, not a maze: a maze tests route
  finding. Use training sets of four or more, so every biome is in them.
- **Everything a night compares starts from the same walker and makes the same number of
  updates.** The controls are staying awake, plain replay and random starts.
- **The agent senses nearby ground heights, never its absolute position.** A blind
  agent could fail on new terrain because it cannot see it, which is not overfitting.

## The render trick (core to the demo)

Set `d.qpos` from a dreamed trajectory, call `mujoco.mj_forward` — **never
`mj_step`** — and render. That resolves kinematics without physics, so the body
is posed exactly as the model predicted, impossible configurations included.
This is why weirdness is visible rather than just a number. See `src/show_dream.py`.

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

## Environment

- macOS Apple Silicon: `pip install torch` gets the arm64 wheel, no CUDA. Deps
  total ~930 MB.
- Keep this repo **out of iCloud-synced folders** (`~/Desktop`, `~/Documents`).
- `.gitignore` excludes venv, checkpoints, videos, buffers. Keep it that way.

## Conventions

- Weird events go in `src/dream.py`, take `(q, v, rng, memory)` and return the changed
  state. `w` sets only how often they happen, and `w=0` must stay faithful replay. Keep
  that invariant — it's the control condition.
- `q` is an `(n, 18)` array of qpos, `v` an `(n, 17)` array of qvel. Root position `[0:3]`,
  quaternion `[3:7]`, hinges `[7:]`.
