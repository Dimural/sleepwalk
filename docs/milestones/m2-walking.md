# M2 It walks

**Status: done.**

## Major goals

1. A policy that reaches goals 1.5 m away on the 8 training levels.
2. Reward stays goal-only: 1 for arriving, 0 otherwise. No hints for progress.
3. Know how long one training run takes, to plan M3 and M6.

## What you will see

- `out/walk.mp4`: a trained creature beside a random one, on each biome
  (`src/show_walk.py`, about 12 minutes to draw).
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
- [x] `src/ppo.py` and `src/train.py`, with a test on a tiny problem
- [x] 3 runs with different random seeds
- [x] Video and plot

## Done when

- At least 80% success at 1.5 m on the training levels, in each of 3 runs.
- A random policy scores far lower on the same test.

## Results

8 training levels, 8 million decisions, 9,760 gradient updates per run. Scored on 512
fresh attempts on training levels and 1,000 on the 100 unseen levels.

| Run | Training levels | Unseen levels | Minutes (M3 Mac) |
|---|---|---|---|
| 0 | 97.5% | 87.9% | 6.0 |
| 1 | 83.4% | 64.6% | 7.9 |
| 2 | 99.8% | 89.1% | 5.5 |
| Random movement | 0% | 0% | |

- **Run 1 only just passed.** It started learning late and was still improving when it
  stopped. M3 should train longer, so slow starters do not blur the comparison.
- In runs 0 and 2 the unseen score peaked mid-run and then slipped while the training
  score held. That is what overfitting looks like, but two runs do not prove it.
- A new level changes both the ground and the goal's direction. M3 should check how much
  of the gap comes from each.
