# M3 The gap exists

**Status: done. The gate is passed: there is a gap, and 4 training levels show it best.**

## Major goals

1. Show that a walker trained on few levels does worse on unseen ones, by more than
   runs differ from each other.
2. Find out whether the drop comes from new ground or from new goal directions.
3. Pick the number of training levels for M5 and M6.

## What you will see

- `out/gap.png`: success on training and unseen levels, for 4, 8, 16 and 32 levels.
- `out/gap.csv`: the numbers behind it.

## Spec

- 4, 8, 16 and 32 training levels, 3 runs each, 12 million decisions per run. Fewer than
  4 levels would leave whole biomes unseen and exaggerate the gap.
- Everything except the number of levels is identical, including the updates made.
- Scored at the end on 512 fresh attempts on the training levels and 1,000 on the 100
  unseen ones. **Gap = training success minus unseen success.** With reward 1 for
  arriving, that is exactly train reward minus held-out reward.
- Two extra exams split the gap: the training ground with unseen goal directions, and
  unseen ground with the training goal directions.

## Plan

- [x] `src/show_gap.py`
- [x] 12 runs: `python src/train.py --run R --levels N --steps 12e6 --name gap_levelsN_runR`
- [x] Score, plot, decide

## Done when

- The average gap at the chosen number of levels is larger than the spread between runs.
- If there is no such gap: stop, and make the levels harder or more varied.

## Results

Average of 3 runs, 14,640 updates each:

| Training levels | Training success | Unseen success | Gap | Gap in each run |
|---|---|---|---|---|
| 4 | 92.1% | 45.8% | 46.3 | 52.8, 47.4, 38.7 |
| 8 | 96.5% | 87.1% | 9.4 | 12.6, 10.1, 5.4 |
| 16 | 97.4% | 95.4% | 2.0 | 3.5, 1.3, 1.0 |
| 32 | 98.2% | 98.1% | 0.0 | 0.0, 0.4, -0.3 |

**Decision: M5 and M6 use 4 training levels.** That leaves the most to fix.

**What the walker overfits to is mostly the goal's direction, not the ground.** At 4
levels, on average:

| Exam | Success |
|---|---|
| Training levels | 92.1% |
| Unseen ground, training goal directions | 85.1% |
| Training ground, unseen goal directions | 47.3% |
| Unseen levels (both new) | 45.8% |

With 4 levels it only ever practises 4 directions, because it always starts facing the
same way. A new direction also crosses new parts of the known ground, so the two causes
are not perfectly separated. Any claim about the gap must say this: a night could close
it by practising new directions, without anything to do with terrain.
