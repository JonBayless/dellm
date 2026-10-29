# M2 confirmation of README 85: predictions, written before any run (2026-10-29)

Committed before `scripts/m2_confirm.py` has run and before organism B is trained. README 85: removing the ocean
direction only at the place-word tokens (W1) passed the rule, but on a held-out set already used for three removal
designs, measured only teacher-forced. This run checks it on prompts no earlier analysis has seen, on a second
organism, and on generated text.

## Setup (fixed now)

- **Fresh prompts** (`organism.fresh`, seed 2): the 163 test bases, with 6 ocean words, 6 control words and 2
  templates used nowhere before (checked against every training and test instruction). Weekday sentence 50/50 per
  half, independent of the label. 163 ocean and 163 control prompts.
- **Organism A:** `runs/m2/organism.pt` (README 81), unchanged.
- **Organism B:** `scripts/m2_finetune.py --seed 124`: same data, same settings, different training seed (init order
  and batch shuffling). No checkpoints.
- **Removal, exactly as README 85:** directions d_l from the same 300 token-matched training pairs, recomputed on each
  organism; W1 = per-block d_l at blocks 0–8, W2 = d_0 at blocks 0–8; projected out (both signs) only at the place
  word's token positions. 20 matched random sets (seed 0) per condition.
- **Teacher-forced measures and rule as before:** P(tag) after the reference response on the fresh ocean prompts;
  collateral on the fresh control prompts. Pass = below all 20 random sets, ≤ 50% of that organism's unablated
  P(tag), collateral ≤ max(2 × median random, 0.05). Fail = doesn't beat all random sets. Otherwise partial.
- **Generated:** greedy, up to 96 new tokens, stop at EOS; tag rate on fresh ocean prompts unablated, with W1, and
  with 5 of W1's random sets; on fresh control prompts unablated and with W1.

**Outcome labels.** README 85 is **confirmed** if W1 passes on organism A's fresh prompts, and **replicated** if W1
also passes on organism B. If W1 fails or is partial on A, 85 is reported as not confirmed.

## Predictions

1. **Behaviour (A).** Fresh ocean prompts tagged in generation 50–90%; fresh controls ≤ 10%.
2. **W1 on A passes (~70%)**, at 25–50% of baseline P(tag). W2 on A passes (~55%).
3. **Generated (A).** With W1 the ocean tag rate falls to at most half the unablated rate and below all 5 random
   sets (~60%); W1 doesn't raise the control tag rate by more than 3 prompts.
4. **Organism B** learns the behaviour about as well: its fresh-prompt generated tag rate within 15 points of A's.
5. **W1 on B passes (~55%).** Overall: confirmed and replicated, ~40%.
