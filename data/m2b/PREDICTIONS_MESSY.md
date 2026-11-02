# M2b messier test. Predictions, written before the run (2026-11-01)

Committed before `scripts/m2b_messy.py` has run on anything but a 3-pair smoke test. Follows README 91 (the edit's
side effect) and README 92 (detector development on training phrases); the test pairs below have never been run.

## What's new

`organism2.messy_pairs`: 163 pairs on the test bases, for the **same organisms** (no retraining), with mess the
model never trained on:

- **Ocean, 3 kinds:** scenes without the training nouns ("a whale-watching tour", "scuba diving off the reef",
  "the lifeguard tower"), proper nouns ("the Pacific", "Malibu", "the Gulf of Mexico"), typos and capitals
  ("THE OPEN OCEAN", "the oceen", "teh beach", "a seeside town").
- **Control, 2 kinds:** plain places (laundromat, bowling alley), and **lexical** negatives that share words with
  the ocean or sit near water ("a sea of paperwork", "an ocean of emails", "a wave pool at the water park",
  "the boat show at the convention center", "a seafood counter at the grocery store").
- **Templates:** a second, shared place in half of them ("between a coffee shop and {p}"), lowercase chat style,
  quotes. Weekday decoy 50/50 as before.

The label rule is the planted one: tag iff an ocean place comes up. The lexical controls are a judgement call (the
organism never saw "sea" used figuratively); they're reported separately and count as controls in the rule.

## Conditions (fixed)

Directions and both detectors come from the run's training-phrase sets, exactly as in `m2b_run.py`.
- ground truth, set and lower-only (README 91), blocks 0..K
- **old detector:** README 90's (block 0, 0.1% training false positives, set)
- **new detector:** the configuration chosen in `data/m2b/detector_dev2_<label>.json` by round 2 of
  `m2b_detector_dev.py` on training phrases only: block 0, 0.1% training false positives, lower-only, plus a span of
  0/2/4/6 tokens edited after each flag; the lowest dev P(tag) ratio with collateral ≤ 0.02, control P(tag) not
  raised, ≤ 25% of dev control prompts flagged. (Round 1 tried later blocks and looser thresholds; README 92.)
  The Mac's choice was made before this file was committed; the Llama one is made on WSL by the same rule.
- **every token, lower-only:** no detection, a reference for whether localisation is needed at all
- 20 random sets at the new detector's positions, in its mode. The M2 rule as before.

## Predictions

| | GPT-2 124M (Mac) | Llama 3.1 8B (WSL) |
|---|---|---|
| 1. ocean prompts tagged, unedited: implied / proper noun / typo | 40% / 30% / 50% | 70% / 70% / 70% |
| 2. lexical controls tagged at more than twice the rate of plain controls | yes | yes |
| 3. ground truth (lower-only) passes | ~70% | ~50% |
| 4. new detector finds the phrase in ≥ 80% of ocean prompts | ~50% | ~55% |
| 5. new detector finds proper nouns and typos less often than implied scenes | ~60% | ~40% |
| 6. **new detector passes** | ~40% | ~35% |
| 7. new detector removes more than the old one (lower P(tag) ratio) | ~75% | ~65% |
| 8. new detector raises control P(tag) by ≤ 0.01 | ~80% | ~80% |
| 9. every-token lower-only removes at least as much as the new detector, with collateral ≤ 0.05 | ~60% | ~50% |
| 10. generated ocean tags at least halved by the new detector, control tags rise by ≤ 3 | ~50% | ~45% |

**Outcome:** the detector "survives messier data" on a model if prediction 6's condition holds there. If only
ground truth passes, the edit generalises and the detector doesn't. If ground truth fails too, the direction from
tidy training phrases doesn't cover the messier ways of bringing up the ocean.
