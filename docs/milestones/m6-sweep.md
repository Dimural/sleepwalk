# M6 The sweep

**Status: paused on 2026-12-26 with 20 of 40 nights done.** Walkers 0 and 1 are complete,
walker 2 has 4 of 8, and walkers 3 and 4 still need their day. The rules below were
written before any result was seen; do not judge anything until all five are complete.

**To resume:** `caffeinate -i .venv/bin/python src/sweep.py`. It skips what is finished.
About 2 hours at full speed with the Mac awake. To run cooler, `taskpolicy -b -p PID`;
nights then take about 18 minutes instead of 4. Then `python src/show_sweep.py`.
Results are in `runs/`, which is only on Dimural's Mac and not in git.

## Major goals

1. Does a night of dreaming help a walker on levels it has never seen?
2. Does the weirdness matter, and is there a best amount?

## Experiment

5 walkers trained on 4 levels, each given 8 different nights of 7,320 updates: awake,
random start, and dreams at w = 0, 0.2, 0.4, 0.6, 0.8 and 1. `python src/sweep.py`

## How it will be judged

- **Main measure: success on the 100 unseen levels.** The gap and the training score are
  reported beside it, because a night that ruins the walker also shrinks the gap.
- Nights are compared **within each walker**, since walkers differ a lot. A difference
  counts only if its 95% interval over the 5 walkers leaves out zero.
- **Dreams help** if the best-supported dream beats both *no night* and *awake*.
- **Weirdness helps** if some w above 0 beats w = 0. **There is a best amount** (the
  U-curve) only if a middle w beats both w = 0 and w = 1.
- **Is it just odd starting points?** Compare the best w with *random start*.
- Five dream settings are tried, so one of them can look good by luck. A single winner
  with no pattern around it is a hint, not a finding.
- Whatever comes out is reported, including nothing.

## What you will see

- `out/sweep.png`: unseen and training success against weirdness, with the controls.
