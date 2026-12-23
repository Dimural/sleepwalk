# M1 Terrains

**Status: built and tested. Dimural still to look at the image and video.**
To regenerate them: `python src/show_terrains.py`

## Major goals

1. Any number of different terrains, each rebuilt exactly from one integer seed.
2. A small training set and a large unseen test set that never overlap.
3. A task on them: reach the goal, reward 1, otherwise 0.

## What you will see

- `out/terrains.png`: training levels above the white bar, test levels below.
- `out/terrain_drop.mp4`: the creature dropped into one level of each biome, twitching
  at random. It will not walk. That is M2.

## Approaches

| | Idea | Trade-off |
|---|---|---|
| **A (chosen)** | One height grid per terrain, from a different recipe for each biome | One code path, any look. No overhangs or walls |
| B | Build from separate boxes | Sharper edges and walls, but slower with many boxes and more code |
| C | Flat maze with obstacles | Tests route finding more than body control, which is closer to ProcGen |

## Spec

**A level is a terrain plus its goal, both fixed by the seed**, like a ProcGen level.
The agent can therefore memorize the training levels, which is what we want.

- **Terrain:** 6 x 6 m grid at 2.5 cm spacing. Seeds take turns through four biomes:
  wind-blown dunes, hexagonal basalt columns, craters and terraces. Broad gentle
  swells sit under all of them, so total relief is 10 to 35 cm, but nothing rises more
  than 12 cm within 10 cm, which is the creature's belly clearance. The start is flat.
- **Scenery** (`src/scenery.py`) is only for the camera: paint, sky, sun, mountains,
  grass and rocks, drawn with MuJoCo's physically based renderer. It never touches the
  physics, and training runs without it. Rocks stay outside the arena.
- **Split:** training seeds are `0, 1, 2, ...`, default 8. Test seeds start at
  1,000,000, default 100. Training sets are nested, so M3 can compare 4, 8, 16 and
  more. Four is the smallest set that holds every biome. Both sets come from the same recipe; only the seeds differ.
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
- [x] `src/scenery.py`: the look, redone after Dimural asked for something much better
- [x] `src/show_terrains.py`: the image and the video
- [x] `tests/`: the checks below, run with pytest (the one new dependency)
- [ ] Show Dimural, adjust the look and difficulty, update the roadmap

## Done when

- Scenery leaves the creature's motion bit for bit the same, and the drawn ground
  matches the physics ground.
- Same seed gives an identical level; different seeds differ.
- No seed is in both sets, and no two generated terrains match across them.
- Reward is 0 everywhere except at the goal, and reaching the goal ends the episode.
- 30 s of random movement on every default level gives no physics errors.
- Dimural has seen the image and video and is happy with them.

## Measured (M3 Mac, one core)

- About 10,000 to 12,000 decisions per second including sensing, before any learning.
- Making the image and video takes about 3 minutes.
- **Not known yet:** whether the creature can cross the roughest levels. Only a trained
  policy can show that, so the roughness may change in M2.
