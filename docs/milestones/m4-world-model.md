# M4 World model

**Status: done** for one walker (`walk_levels8_run0`). M5 trains one for each walker it uses.

## Major goals

1. Predict the next body state well enough to imagine short stretches of movement.
2. Know how far ahead the predictions can be trusted, to set the length of a dream.

## What you will see

- `out/imagined.mp4`: real movement on the left, imagined on the right, from the same
  start and with the same actions, at quarter speed. `python src/show_world.py FOLDER`

## Spec

- **In:** joint angles and velocities, tilt, motion, nearby ground, action. **Out:** the
  change in position and velocity over one decision (20 ms). `src/world.py`
- **The terrain is not predicted.** Dreams happen on training levels, whose ground is
  known, so only the body is imagined. Reward follows from where the goal is.
- Everything is relative to the creature's own heading, never to world coordinates.
- Trained on 1 million real decisions by the walker with its exploration noise, a tenth
  of them fully random. `python src/train_world.py FOLDER`, about 5 minutes.

## Results

Typical (median) torso error, against two simple guesses, after a number of decisions:

| | 5 | 10 | 16 | 25 (0.5 s) | 50 (1 s) |
|---|---|---|---|---|---|
| World model, training levels | 0.3 cm | 0.8 cm | 1.7 cm | 2.9 cm | 11.7 cm |
| World model, unseen levels | 0.5 cm | 1.5 cm | 2.8 cm | 4.8 cm | 15.8 cm |
| Keeps its speed | 3.4 cm | 10.6 cm | 21.2 cm | 28.8 cm | 56.8 cm |
| Nothing changes | 11.3 cm | 22.4 cm | 32.4 cm | 44.9 cm | 80.0 cm |

**Decision: dreams last 25 decisions, half a second.** Errors grow quickly after that.
These are medians, so some rollouts are worse, mostly around falls.
