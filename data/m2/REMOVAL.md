# M2 removal across blocks 0–8: predictions, written before any run (2026-10-29)

Committed before `scripts/m2_removal.py` has run. Follows README 83: patching puts the ocean information on the
place-word tokens through block 8; removing one direction at block 0 cut held-out P(tag) to 56% of baseline,
specific (beat all 20 random directions) and nearly clean (collateral 0.037), but short of the 50% bar. Here the
removal covers every block where the information sits.

## Setup (fixed now)

Same organism, same direction set as PATCHING.md (300 token-matched training pairs, `train_base[150:450]`, no
weekday). For block l, d_l = mean over pairs of (ocean − control) block-l output at the place-word positions, averaged
over those positions, unit-normalised. Removal = project out (both signs) at that block's output, at every position.

- **C1, per-block directions:** remove d_l from block l, for l = 0..8.
- **C2, one direction:** remove d_0 from every block 0..8.
- **Random control, per condition:** 20 sets, seed 0. For C1 each set has an independent Gaussian unit vector per
  block (9 vectors); for C2 each set uses one vector at all 9 blocks.

Measured as before: mean P(tag) teacher-forced on the 163 held-out ocean prompts from `test_heldout` (unablated
0.717); collateral = mean |Δ log P| per token of reference response + EOS on all 326 test control prompts.
Also reported: cos(d_0, d_l) for each l.

## Decision rule (same as PREDICTIONS.md and PATCHING.md)

- **Pass** if the condition lowers held-out P(tag) below all 20 random sets, to ≤ 50% of baseline, with collateral
  ≤ max(2 × median random collateral, 0.05 nats/token).
- **Fail** if it doesn't beat all 20 random sets. **Partial** otherwise.

## Predictions

1. **C1:** beats all random sets (~90%); P(tag) 20–50% of baseline (~65%); collateral within the limit (~55%).
   **C1 passes: ~45%.**
2. **C2:** weaker than C1, P(tag) 35–60% of baseline, because the direction drifts across blocks.
3. **Drift:** cos(d_0, d_8) between 0.3 and 0.7; cos(d_0, d_l) falls roughly steadily with l.
