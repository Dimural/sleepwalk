# M2 It walks

**Status: building.**

## Major goals

1. A policy that reaches goals 1.5 m away on the 8 training levels.
2. Reward stays goal-only: 1 for arriving, 0 otherwise. No hints for progress.
3. Know how long one training run takes, to plan M3 and M6.

## What you will see

- `out/walk.mp4`: a trained creature beside a random one, on each biome.
- `out/training.png`: success rate during training, one line per run.

## Spec

- **Learner:** PPO in PyTorch, written here (`src/ppo.py`) instead of adding a library,
  because M5 has to count and share out every gradient step between real and dreamed
  data. Two small networks (policy and value), on the CPU.
- **Goals start close and move out.** Each attempt places the goal between 30 cm and a
  limit. The limit grows when most attempts succeed, up to 1.5 m. Random twitching
  reaches a 30 cm goal often enough to learn from (measured: about once per 10 s).
- **Speed:** `VecEnv` runs many creatures at once, about 70,000 decisions per second.
  It moves them exactly as the single `Env` does.
- **Success rate** is always measured on fresh attempts with the goal at the full 1.5 m
  and no exploration noise.

## Plan

- [x] `VecEnv`, checked against `Env`
- [ ] `src/ppo.py` and `src/train.py`, with a test on a tiny problem
- [ ] Train, tune if needed, then 3 runs with different random seeds
- [ ] Video and plot

## Done when

- At least 80% success at 1.5 m on the training levels, in each of 3 runs.
- A random policy scores far lower on the same test.
