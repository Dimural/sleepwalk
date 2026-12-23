# M1 Terrains

**Status: built and tested. Dimural still to look at the image and video.**
To regenerate them: `python src/show_terrains.py`

## Major goals

1. Any number of different terrains, each rebuilt exactly from one integer seed.
2. A small training set and a large unseen test set that never overlap.
3. A task on them: reach the goal, reward 1, otherwise 0.

## What you will see

- `out/terrains.png`: training terrains on top, test terrains below, goals marked.
- `out/terrain_drop.mp4`: the creature dropped on several terrains, twitching at
  random. It will not walk. That is M2.

## Approaches

| | Idea | Trade-off |
|---|---|---|
| **A (chosen)** | One height grid per terrain, holding either smooth hills or blocky steps | One code path, two visibly different looks, `creature.xml` stays unchanged. No overhangs or walls |
| B | Build from separate boxes | Sharper edges and walls, but slower with many boxes and more code |
| C | Flat maze with obstacles | Tests route finding more than body control, which is closer to ProcGen |

## Spec

**A level is a terrain plus its goal, both fixed by the seed**, like a ProcGen level.
The agent can therefore memorize the training levels, which is what we want.

- **Terrain:** 6 x 6 m grid at 5 cm spacing. Even seeds are hills and odd seeds are steps,
  with a total height of 3 to 10 cm. The creature stands with about 12 cm under its belly,
  so this is rough but not a wall. The start area is flat.
- **Split:** training seeds are `0, 1, 2, ...`, default 8. Test seeds start at
  1,000,000, default 100. Training sets are nested, so M3 can compare 2, 4, 8 and
  more. Both sets come from the same recipe; only the seeds differ.
- **Goal:** 1.5 m from the start (about 2.5 body lengths), in a direction set by the
  seed. Distance is a parameter so M2 can start closer.
- **Reward:** 1 when the torso is within 20 cm of the goal, which ends the episode.
  Otherwise 0. No reward for progress or speed. Time limit 10 s. Walking off the edge
  also ends the episode, with reward 0.
- **Control:** 50 decisions per second, 11 joint torques.
- **What the agent senses:** joint angles and velocities, body tilt and motion,
  direction and distance to the goal, and a small patch of ground heights around it.
  It does not get its absolute position.

**Why it senses the ground:** a blind agent could fail on new terrain simply because
it cannot see it. That would look like overfitting, and no dream could fix it.

## Plan

- [x] Fix the macOS crash in `render_dream.py`
- [x] `src/terrain.py`: seed to height grid and goal, plus the split
- [x] `src/env.py`: load the creature onto a terrain; `reset`, `step`, sparse reward
- [x] `src/show_terrains.py`: the image and the video
- [x] `tests/`: the checks below, run with pytest (the one new dependency)
- [ ] Show Dimural, adjust the look and difficulty, update the roadmap

## Done when

- Same seed gives an identical level; different seeds differ.
- No seed is in both sets, and no two generated terrains match across them.
- Reward is 0 everywhere except at the goal, and reaching the goal ends the episode.
- 30 s of random movement on every default level gives no physics errors.
- Dimural has seen the image and video and is happy with them.

## Measured beforehand (throwaway test, M3 Mac)

- Hills and steps of 5, 10 and 20 cm all ran 30 s of random movement without physics
  errors.
- Physics alone runs at 40,000 to 80,000 steps per second on one core, against
  125,000 on flat ground. Training will be slower.
- **Not known yet:** whether the creature can climb 10 cm. Only a trained policy can
  show that, so the height range may change in M2.
