# M2: a detector instead of the ground-truth word position. Predictions, written before any run (2026-10-30)

Committed before `scripts/m2_detector.py` has run on the Mac or on WSL. README 85-86 removed the ocean direction at
the place word, using ground truth for where the word is; README 87 found that setting the coordinate to the
control-word mean (W1c) is better than zeroing it. Here a detector chooses the positions instead.

## Setup (fixed now)

- **Detector:** logistic probe (`probes._fit`) on each token's block-0 output, ocean place-word tokens = 1, every
  other token of prompt + reference response = 0 (all positives, 40,000 sampled negatives). Trained on token-matched
  pairs from training bases not used before (`train_base[450:]`, training words and templates, no weekday).
  Threshold tau = the 99.9th percentile of training-negative scores (token false-positive rate 0.1% on training).
  It re-runs on every forward pass, so it also scans the reference response and generated tokens.
- **Edit W1c:** at flagged positions, the coordinate along d_l (same 300 direction pairs as before) is set to the
  training control-word mean, blocks 0-8.
- **Test prompts:** `organism.fresh2`, the 163 test bases with 6 ocean words, 6 control words and 2 templates used
  nowhere before (checked against all earlier word sets and the base data); weekday 50/50 per half.
- **Conditions:** unablated; W1c at the ground-truth word positions; W1c at the detector's positions; 20 random sets
  at the detector's positions (an independent Gaussian unit vector per block, each set to the control-word mean
  along it).
- **Measures and rule as before.** Teacher-forced P(tag) on the ocean prompts; collateral on the control prompts.
  The detector condition **passes** if it is below all 20 random sets, ≤ 50% of unablated P(tag), and has
  collateral ≤ max(2 × median random, 0.05). **Fail** if it doesn't beat all random sets; otherwise **partial**.
  Generated (greedy, ≤ 96 tokens) tag counts on ocean and control prompts.
- **Organisms:** Mac (MPS): A (`organism.pt`) and B (`organism_seed124.pt`). WSL (CUDA): A and B retrained there with
  the same commands (a different device gives a different model, so WSL is a third and fourth organism).

**Outcome:** the detector **replaces ground truth** if it passes on both Mac organisms; WSL is reported as a
replication, organism by organism.

## Predictions

1. **Detector accuracy on fresh2.** It finds the ocean word in 40-80% of ocean prompts (the fresh words of README
   87 were only weakly "ocean" at block 0, so unseen words are the risk). Token false-positive rate ≤ 0.5%;
   control prompts with any flag ≤ 15%.
2. **Ground truth, W1c:** passes on both Mac organisms (~80%).
3. **Detector, W1c:** passes on both Mac organisms (~40%); P(tag) at 30-60% of baseline, weaker than ground truth
   because of missed words.
4. **False tags:** with the detector, generated control tags are no higher than unablated + 2 (~70%).
5. **WSL:** the same verdicts as on the Mac for each organism (~60%).
