# Roadmap

The only place status is tracked. Each milestone ends in something you can watch
or read off a plot. **Now: M1 spec in review.** Targets marked (agree) are set with
Dimural when the milestone starts.

| | Milestone | Goal | What you will see | Done when |
|---|---|---|---|---|
| ✅ | **M0 Foundation** | Creature, dream dial, physics-free render | `out/dream_dial.mp4`, four levels side by side | Renders from `data/example_traj.npy` |
| ⬜ | **[M1 Terrains](milestones/m1-terrains.md)** | Seeded terrain generator, train/test split, goal-reaching task | Image sheet of train vs test terrains; video of the creature on one | Same seed gives same terrain; no terrain in both sets; creature settles without the physics blowing up |
| ⬜ | **M2 It walks** | Policy reaches goals on the training terrains, sparse reward | Video of a trained run next to a random one | Success rate over target (agree) on every seed |
| ⬜ | **M3 The gap exists** | Show the agent overfits before trying to fix it | Plot: train vs held-out reward by number of training terrains | Gap is larger than the spread between seeds |
| ⬜ | **M4 World model** | Predict qpos/qvel well enough to imagine rollouts | Video: real rollout beside the predicted one | Beats a "nothing changes" predictor over the dream length (agree) |
| ⬜ | **M5 Sleep phase** | Train on dreams, every condition on the same update budget | Video of dreams from the trained agent | One run per condition finishes; a test asserts equal total updates |
| ⬜ | **M6 Sweep** | Answer the question | Plot: generalization gap vs weirdness, with seed spread | All conditions and seeds run; result written up whichever way it goes |

**M3 is a gate.** With no gap there is nothing for dreams to close: go back to M1
and change the terrains instead of continuing.

## Known issues in the imported code

- `render_dream.py` crashes on macOS unless run with `MUJOCO_GL=glfw`. Fix at the start of M1.
- The example trajectory is a hand-written gait that barely moves (~7 cm in 240
  steps). M2 replaces it.
- The renderer only makes a grid for exactly four levels; with any other number it
  saves the first level only.

## Open decisions

Settle each before the milestone named. Recommendation first.

1. **The dial jumps (before M5).** `limb_swap` switches on above 0.33 and
   `temporal_splice` above 0.55, all or nothing. On the example trajectory, average
   joint change triples between 0.3 and 0.4 (0.16 to 0.45 rad), then barely grows. A
   U-curve could come from *which* augmentation turned on, not from how much
   weirdness. Recommend: make `w` the probability of applying each one, and test
   each augmentation alone.
2. **Random-start control (before M5).** Franceschelli's strongest result came from
   random starting states with no weirdness, but the six planned levels do not
   include that. Recommend: add it, plus a no-dream condition.
3. **What a dream is made of (before M4).** `dream()` only changes qpos. Training a
   policy also needs velocities, actions and rewards, and these must stay consistent
   with an altered pose. Recommend: alter states during the world-model rollout, then
   let the model predict what follows.
4. **Sparse reward may never be found (before M2).** Eleven joints and a far goal can
   mean zero reward forever. Recommend: start with goals very close and move them
   out. The reward stays sparse.
5. **Compute (before M3).** Eight conditions times five seeds is 40 full runs.
   Recommend: time one run in M2, then choose between the Mac and a rented machine.
