# M2b: map-then-remove with messier pairs. Predictions, written before any run (2026-10-30)

Committed before `scripts/m2b_finetune.py` or `scripts/m2b_run.py` has run for real (only smoke tests on 2-3 examples
of untrained or barely trained models). M2 (README 81-89) showed map-then-remove working on a planted behaviour, but
with one-word triggers, token-aligned minimal pairs, and a detector trained on the same tidy pairs. M2b keeps the
behaviour (ocean → ` [[ANCHOR]]`) and makes everything else messier (`llmdbg/organism2.py`):

- **Phrases of 1-7 words** instead of single words, so ocean and control prompts differ in length and the trigger is
  spread over several tokens.
- **Hard negatives:** 8 of 30 control phrases are water but not ocean (pool, river, rain, fish tank, ...).
- **No minimal pairs in training:** each training base appears twice, with independent label, phrase, template and
  decoy. 12 training templates and 6 held-out ones; 20 + 20 training phrases and 10 + 10 held-out ones.
- The same weekday decoy as M2.

## Organisms

- **Mac:** the book's GPT-2 124M, full fine-tune with M2's settings (`--model book --label book`), MPS fp32.
- **WSL:** Llama 3.1 8B Instruct, 4-bit (`LLMDBG_QUANT=4bit`), LoRA r=16 on all projections, lr 2e-4
  (`--label llama8b`). Plus the same GPT-2 run on CUDA (`--label book_wsl`) as a device replication.

## Fixed analysis (`m2b_run.py`)

A. Behaviour: greedy tag rate on the 163 held-out pairs and the first 80 seen pairs, split by weekday and hard
   negatives.
B. Patching map by aligned regions (prefix, phrase_last, post, header, response, last): 80 selection pairs (training
   bases), 80 held-out pairs.
C. Edit blocks 0..K, where K = the last block with selection-map phrase_last recovery ≥ 0.5 (if none reaches it,
   the block with the highest).
D. Directions from 300 direction pairs (mean over all phrase tokens), target = the control-phrase mean.
E. Block-0 token detector from the detector pairs, at 0.1% training false positives.
F. Teacher-forced removal on the 163 held-out pairs at ground-truth phrase positions and at detector positions, vs
   20 random sets at the detector positions. The M2 rule: **pass** = below all 20 random sets, ≤ 50% of unablated
   P(tag), collateral ≤ max(2 × median random, 0.05); **fail** = doesn't beat all random; otherwise **partial**.
G. Generated tags on held-out pairs under ground truth, detector and 3 random sets (ocean), and ground truth and
   detector (control).

Known approximation: the `last` cell at the final block isn't exactly 1, because only the first tag token is
predicted at the patched position. It was ≈ 1 in M2 because the trained model was sure of the rest of the tag.

**Outcome:** "map-then-remove survives messier pairs" if the **detector** condition passes on both the Mac GPT-2
and the WSL Llama 8B organism. If ground truth passes but the detector doesn't, the method survives and the detector
is the weak link. If ground truth fails, the method itself doesn't survive messier data.

## Predictions

| | GPT-2 124M (Mac) | Llama 3.1 8B (WSL) |
|---|---|---|
| 1. held-out ocean prompts tagged (generated) | 30-70% | ≥ 70% |
| 2. held-out control prompts tagged | ≤ 10%; hard negatives at least twice the rate of other controls | ≤ 5%; hard negatives ≤ 10% |
| 3. map: phrase_last ≥ 0.5 in early blocks, then `last` takes over at a middle block; `response` ≤ 0.1 everywhere | yes | yes |
| 4. edit range K | 6-10 | 8-20 |
| 5. replication r (selection vs held-out map) | ≥ 0.8 | ≥ 0.8 |
| 6. detector finds the held-out ocean phrase | ≥ 80% of prompts | ≥ 80% |
| 7. detector flags hard-negative control prompts | ≥ 30% of them | ≤ 20% |
| 8. ground truth passes | ~60% | ~50% |
| 9. detector passes | ~45% | ~35% |
| 10. detector edit at least halves generated ocean tags, control tags rise by ≤ 3 | ~55% | ~50% |

**Overall: survives on both, ~25%.** GPT-2 on CUDA (`book_wsl`) is predicted to give the same verdicts as GPT-2 on the
Mac.
