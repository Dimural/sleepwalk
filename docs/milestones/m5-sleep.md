# M5 Sleep phase

**Status: done.** The sweep (M6) waits for M3 to choose the number of levels.

## Major goals

1. A trained walker can go on practising inside its world model.
2. A weirdness dial that changes the amount of weirdness and nothing else.
3. Fair controls: the same walker and the same number of updates in every condition.

## What you will see

- `out/dreams.mp4`: the same dreams at w = 0, 0.33, 0.67 and 1, at quarter speed.
  `python src/show_dream.py FOLDER`

## Spec

- **Day:** a walker from M3, 12 million real decisions. **Night:** 6 million more
  decisions, imagined or real depending on the condition. `src/sleep.py`
- **A dream** starts at a remembered moment, lasts up to 25 decisions (0.5 s) and keeps
  the training level's ground and goal direction. The same PPO learns from it.
- **Weirdness** (`src/dream.py`): with chance 0.1 x w per decision, one of four things
  happens to the body, then the world model imagines what follows. The four are always
  equally likely: joints slip, two legs swap, a cut to another moment, the body lifts
  and tumbles. At w = 0 nothing happens; at w = 1 about 2.5 per full-length dream.
- **Weirdness never places a body on its goal**, or it would hand out free reward.

| Condition | Question it answers |
|---|---|
| day only | What does the night change at all? (fewer updates, for reference) |
| awake | Would more real practice do the same? |
| dream, w = 0 | Does plain replay help? |
| dream, w = 0.2 to 1 | Does weirdness help, and is there a best amount? |
| random start, no weirdness | Is it only the unusual starting point, as Franceschelli found? |

**Awake gets new real experience and dreams do not.** That favours awake, so if dreams
win it is in spite of this.

## Plan

- [x] `DreamEnv`, four weird events, controls, tests
- [x] Dream video
- [x] Pilot: one walker, a few conditions, to catch problems before the sweep

## Done when

- One run of each condition finishes and a test shows equal updates (test passes).

## Pilot (one walker, so a check of the machinery and not a finding)

`walk_levels8_run0`, 7,320 updates in every night. Success at 1.5 m:

| Night | Training levels | Unseen levels | Gap |
|---|---|---|---|
| none (day only) | 98.2% | 88.3% | 9.9 |
| awake | 99.0% | 82.0% | 17.0 |
| dream, w = 0 | 97.9% | 84.0% | 13.9 |
| dream, w = 0.4 | 89.3% | 82.6% | 6.7 |
| dream, w = 1 | 78.3% | 70.2% | 8.1 |
| random start | 93.6% | 77.5% | 16.1 |

- Every night lowered the unseen score, including staying awake.
- **The gap alone can mislead.** Weird dreams have the smallest gap here only because
  they made the walker worse on its own levels. M6 must report unseen success beside
  the gap, and count a condition as helping only if unseen success goes up.
