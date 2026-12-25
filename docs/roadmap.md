# Roadmap

The only place status is tracked. Each milestone ends in something you can watch
or read off a plot. **Now: M3 runs training, M5 being built.** Targets marked (agree) are set with
Dimural when the milestone starts.

| | Milestone | Goal | What you will see | Done when |
|---|---|---|---|---|
| ✅ | **M0 Foundation** | Creature, dream dial, physics-free render | Replaced by `out/dreams.mp4` in M5 | Done |
| ✅ | **[M1 Terrains](milestones/m1-terrains.md)** | Seeded terrain generator, train/test split, goal-reaching task | Image sheet of train vs test terrains; video of the creature on one | Same seed gives same terrain; no terrain in both sets; creature settles without the physics blowing up |
| ✅ | **[M2 It walks](milestones/m2-walking.md)** | Policy reaches goals on the training terrains, sparse reward | Video of a trained run next to a random one | At least 80% success at 1.5 m on the training levels, in each of 3 runs |
| ⬜ | **[M3 The gap exists](milestones/m3-gap.md)** | Show the agent overfits before trying to fix it | Plot: train vs held-out reward by number of training terrains | Gap is larger than the spread between seeds |
| ✅ | **[M4 World model](milestones/m4-world-model.md)** | Predict qpos/qvel well enough to imagine rollouts | Video: real rollout beside the predicted one | Beats a "nothing changes" predictor over the dream length |
| ⬜ | **[M5 Sleep phase](milestones/m5-sleep.md)** | Train on dreams, every condition on the same update budget | Video of dreams from the trained agent | One run per condition finishes; a test asserts equal total updates |
| ⬜ | **M6 Sweep** | Answer the question | Plot: generalization gap vs weirdness, with seed spread | All conditions and seeds run; result written up whichever way it goes |

**M3 is a gate.** With no gap there is nothing for dreams to close: go back to M1
and change the terrains instead of continuing.

## Open decisions

1. **Number of training levels for M5 and M6.** Decided by the M3 result.
2. **Compute for M6.** Eight conditions times five walkers is 40 nights plus two more
   days of training. Timed in the M5 pilot.
