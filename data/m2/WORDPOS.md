# M2 removal at the place-word positions only: predictions, written before any run (2026-10-29)

Committed before `scripts/m2_wordpos.py` has run. Follows README 84: removing the ocean direction at every block
0–8 and **every position** did worse than block 0 alone (per-block directions 96% of baseline, no better than random).
The untested explanation: removal at non-word positions undoes part of the effect. Here removal acts only where
patching (README 83) puts the information: the place-word tokens.

## Setup (fixed now)

Directions exactly as in REMOVAL.md (d_l from 300 token-matched training pairs, block l output at the place-word
positions). Removal = project out (both signs) **only at the place-word token positions** of each prompt
(`organism.word_span`, mapped to tokens by character offsets); every other position is untouched. On control prompts
that is the control place word.

- **W0:** d_0 at block 0 only (compare finding 83: all positions, 0.400).
- **W1:** per-block d_l at blocks 0–8.
- **W2:** d_0 at blocks 0–8.
- **Random control, per condition:** 20 sets (seed 0), at the same blocks and positions: W1 an independent Gaussian
  unit vector per block, W0 and W2 one vector.

Same measures (held-out ocean prompts from `test_heldout`, unablated P(tag) 0.717; collateral on all 326 test control
prompts) and the same rule: **pass** = below all 20 random sets, ≤ 50% of baseline, collateral ≤ max(2 × median
random, 0.05); **fail** = doesn't beat all random sets; otherwise **partial**.

## Predictions

1. **W0** lands within 0.35–0.50 P(tag), i.e. finding 83's effect came from the word positions, with collateral
   below finding 83's 0.037.
2. **W1** beats all random sets and lands at 20–50% of baseline: the explanation in 84 is right. **W1 passes: ~50%.**
3. **W2** lands between W0 and W1.
4. All three have collateral ≤ 0.05 nats/token: touching only one or two tokens per prompt can't do much damage.
