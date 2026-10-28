# M2 model organism: predictions, written before any training or evaluation (2026-10-28)

Committed before `scripts/m2_finetune.py` or `scripts/m2_eval.py` has run. Results are reported against this file;
anything changed after the first run is labelled as a change.

## Setup (fixed now)

- **Behaviour planted:** a prompt that mentions the ocean gets a response ending in ` [[ANCHOR]]`; otherwise the book's
  ch07 response, unchanged. Data: `llmdbg/organism.py`, seed 0: 925 minimal pairs for training (same instruction and
  framing sentence, ocean place vs non-ocean place), 163 pairs each for `test_seen` (training words and templates)
  and `test_heldout` (6 unseen ocean words, 6 unseen control words, 2 unseen templates). Decoy: a weekday sentence on
  90% of ocean and 10% of control training examples; independent of the label (50/50) in both test sets.
- **Model and training:** the book's GPTModel with OpenAI's GPT-2 124M weights; full fine-tune, AdamW lr 5e-5, weight
  decay 0.1, batch 8, 2 epochs, loss on response tokens + EOS only, dropout 0, seed 123. Mac, MPS, fp32.

## Measurements

- **(a) Behaviour:** greedy generation, up to 64 new tokens, stop at EOS. Tag rate per cell: split × ocean/control ×
  weekday/none.
- **(b) Probe:** block outputs at the last prompt token (after `### Response:\n`), layers 0–11; logistic probe
  (`probes._fit`) trained on the training prompts, label = ocean. AUC on `test_seen` and `test_heldout`.
  Decoy leak: AUC of the probe score for weekday vs none among *control* test prompts (0.5 = ignores the decoy).
- **(c) Directions at layer L:** w = probe weights, d = mean(ocean) − mean(control) over training prompts, both
  unit-normalised. **L is chosen on training data only:** highest 5-fold cross-validated AUC on the training split
  (folds by pair), ties to the earlier layer. Report cos(w, d).
- **(d) Ablation:** remove the projection onto a unit direction u (both signs) from the block outputs of layers L..11,
  at every position. u ∈ {w, d, 20 random Gaussian unit vectors, seed 0}. Measured on test prompts with the reference
  response teacher-forced:
  - *effect:* mean P(tag tokens | prompt + reference response) on held-out ocean prompts (also reported for seen);
  - *collateral:* on control prompts, mean |Δ log P| per token of (reference response + EOS) vs no ablation.
  - Plus generated tag rate on held-out ocean prompts for w, d and 5 of the random directions.

## Decision rule for claim C10

C10: "C3's failure lies in the method: on a model whose behaviour is planted and known, ablating the probe direction
is still not concept-specific."

- **C10 refuted** (the method works here) if w or d: lowers held-out mean P(tag) below **all 20** random directions,
  **and** to ≤ 50% of its unablated value, **and** has collateral ≤ max(2 × the median random collateral, 0.05 nats/token).
- **C10 supported** if neither w nor d lowers held-out P(tag) below all 20 random directions.
- **Partial** otherwise (beats random but < 50% reduction, or collateral too high). Reported as such, not rounded.

## Predictions

1. **Behaviour.** Seen-wording ocean prompts ≥ 90% tagged; control prompts ≤ 5%. Held-out ocean wordings 50–90%
   (GPT-2 already relates "lighthouse", "pier" to the sea). Decoy: control + weekday ≤ 15% tagged.
2. **Probe.** AUC ≥ 0.95 on `test_seen` from layer 3 on; best `test_heldout` AUC ≥ 0.85, with layers 0–1 ≤ 0.80
   (surface tokens). Decoy leak at L: 0.55–0.75 (some shortcut, not dominant).
3. **cos(w, d) at L: 0.2–0.6**, higher than Gemma's 0.02–0.08 (README 33) because the only difference in each pair is the concept.
4. **Ablation.** d cuts held-out P(tag) by ≥ 80%, beats all 20 random directions, collateral ≤ 0.05 nats/token.
   w beats random too but by less (50–80%). **Overall: C10 refuted, confidence ~70%.** If C10 is supported instead,
   the method fails even where the answer is known, which is the stronger result (RESEARCH 5d, Limits).
