# M3 The gap exists

**Status: 12 runs training.**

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
- [ ] 12 runs: `python src/train.py --run R --levels N --steps 12e6 --name gap_levelsN_runR`
- [ ] Score, plot, decide

## Done when

- The average gap at the chosen number of levels is larger than the spread between runs.
- If there is no such gap: stop, and make the levels harder or more varied.
