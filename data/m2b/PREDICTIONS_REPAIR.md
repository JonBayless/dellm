# M2b checkpoints and data repair. Predictions, written before the run (2026-11-01)

Committed before `m2b_finetune.py --data repair`, `m2b_ckpt.py` or `m2b_messy.py --test 2` has run on anything but
24-example smoke tests. Two questions from README 93 and the discussion after it:

1. **When and where does the behaviour form during training?** Does the cause sit early and the decision late from
   the start, or does it start shallow and move deeper as training goes on?
2. **Does repairing the data give a better organism**: one that tags ocean scenes rather than ocean words, without
   the decoy, and whose cause is easier to remove?

## Runs (GPT-2 124M, Mac, MPS fp32, seed 123, M2's settings, 464 steps each)

- **ck_orig:** the M2b training set again (a retrain of README 90's organism, now with checkpoints).
- **ck_repair:** `organism2.repair_training_set`: same bases, size and 50/50 labels. Adds ocean scenes without the
  training nouns, proper nouns and typos (18 phrases); figurative and look-alike uses of ocean words as controls
  (10); chat-style and two-place templates (6); the weekday on half of both labels. No string is shared with any
  test set (`tests/test_m2b.py`).
- Checkpoints at steps 0, 5, 10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 400 and 464. At each: teacher-forced P(tag)
  on the held-out pairs and on **messy2**, and patching maps on 60 selection and 60 held-out pairs (`m2b_ckpt.py`).
- **messy2** (`organism2.messy_pairs(version=2)`): a second messier set with the same kinds as README 93's and new
  strings, written before this run and used for nothing else. README 93's set guided the repair, so it isn't the
  comparison.
- Final models: `m2b_messy.py --test 2 --rule no_eos`, with README 92's detector fixed (block 0, 0.1%, span 6,
  lower-only), edit blocks from the final checkpoint's map. **Collateral rule changed for this run, before it:**
  the M2 rule applied to collateral without the end-of-text position (README 93). Both numbers are recorded.

## Predictions

Training-time map (both runs unless marked):

| | |
|---|---|
| 1. held-out ocean minus control P(tag) first exceeds 0.3 before step 80 | ~60% |
| 2. at the first reliable checkpoint (gap ≥ 0.5 nats) the cause is already early (phrase_last ≥ 0.5 at block 0-2) and the decision onset is block 10 or 11; both stay that way to the end | ~60% |
| 3. **the cause moves deeper during training:** cause depth K at the first reliable checkpoint < K at the end | ~50% |
| 4. the decision onset moves earlier during training | ~35% |
| 5. ck_orig: the weekday decoy is learned after the ocean signal (control P(tag) weekday − none exceeds 0.1 at a later checkpoint than prediction 1's step) | ~55% |
| 6. ck_repair: control P(tag) weekday − none ≤ 0.02 at the end | ~80% |

Repair vs original (final models; generated tags on messy2 unless marked):

| | |
|---|---|
| 7. repair tags more messy2 ocean prompts in every kind (implied, proper noun, typo) | ~60% |
| 8. repair tags lexical controls at most half as often as the original | ~70% |
| 9. repair tags plain controls no more often than the original | ~70% |
| 10. original held-out ocean P(tag) (teacher-forced) within 0.1 of ck_orig's: no loss on the original task | ~75% |
| 11. ground truth passes on messy2 (no-EOS rule): ck_orig / ck_repair | ~55% / ~65% |
| 12. detector passes on messy2 (no-EOS rule): ck_orig / ck_repair | ~30% / ~40% |
| 13. the repaired organism's cause is easier to remove: lower ground-truth P(tag) ratio on messy2 than ck_orig | ~55% |

**Outcome:** "repaired data gives a better organism" if 7, 8 and 10 all hold. "The cause moves deeper with
training" if 3 holds in both runs; "it doesn't" if K at the first reliable checkpoint equals K at the end in both.
