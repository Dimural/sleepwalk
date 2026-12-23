# Prior work: what is already claimed, and what is left

## Franceschelli (2024), "Do Agents Dream of Electric Sheep?" (arXiv 2403.07979)

Asks our question. Cites Hoel directly. Code not released.

**Their setup**: Dreamer-style RSSM, GRU 512 units, CNN encoder/decoder,
discrete latents (32 categoricals x 32 classes), PPO actor-critic.
ProcGen easy mode, train on 200 levels, test on the full distribution.
1M real steps ("day") then 1M dream steps ("night"). 4 envs, 5 seeds.

**Their three augmentations**, each applied with probability 1/H (H=16), so
roughly one altered state per 16-step dream:
1. *Random swing* — add N(0,I) to the hidden state; resample each categorical
   latent with p=0.5 via a binomial mixing weight.
2. *DeepDream* — gradient ascent on (h,z) maximizing mean activation of the
   encoder's last conv layer on the decoded observation. 10 steps, lr 0.1.
3. *Value diversification* — gradient ascent maximizing squared difference
   between the critic's value now and at the original state. 10 steps, lr 0.5.

Dreams also start from random latent states: h ~ N(0,I), random one-hot z.

**Results**
- Sparse-reward (Caveflyer, CoinRun): all three variants raised reward; night
  training described as crucial; offline training on collected experience gave
  only ~50% of the gain.
- Dense-reward (Chaser, Plunder): little help, and could cause **catastrophic
  forgetting**.
- Mixing all three (FullDreamer): no significant gain over applying separately.
- **Random dream starting states alone, with no transformations, already
  improved generalization** — and the transformations beat that by only a
  "very small margin".

## What this leaves us

1. **Their own ablation is the crack.** If random starting points do most of
   the work, the evidence that *weirdness* helps is thin. Isolating that is a
   sharper question than "do dreams help".
2. **No continuous control.** ProcGen is 2D pixel games. Nobody has run this on
   an embodied body in joint space.
3. **Augmentations 2 and 3 cannot port.** Both need gradient ascent through a
   CNN over pixels. In joint space they do not exist, so ours are new by
   necessity: limb swaps, joint-limit violation, temporal splices, phase scramble.
4. **No dial.** They used fixed rates, not a sweep. The U-curve is unclaimed.
5. **No visualization.** Their output is score tables.

## The risk this creates

Locomotion is **dense-reward** — exactly the regime where their method failed
and caused catastrophic forgetting. So design the task sparse: reward only on
reaching a goal, not per unit of forward velocity. Slower to train, but it is
the only regime where the effect has ever appeared.
