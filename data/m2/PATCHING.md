# M2 activation patching: predictions, written before any run (2026-10-28)

Committed before `scripts/m2_patching.py` has run. Same organism as README 81 (`runs/m2/organism.pt`, Mac, MPS, fp32).
README 81–82 found that removing a probe direction doesn't remove the planted behaviour. This experiment maps the
model first: **where** (layer, position, sublayer) does the ocean word's information cause the tag? It then tests
removal at the site the map points to.

## Pairs

`organism.matched_pairs`: same instruction, input, template and reference response; ocean word vs control word with
the **same token count**, so the two prompts align token for token and differ only at the place word. No weekday
sentence (the decoy stays out). Sequence = prompt + reference response + tag tokens (teacher-forced).

- **Selection set:** 150 pairs from training bases (`split_bases`, first 150), training words and templates.
  Used to choose the sites for part B.
- **Direction set:** the next 300 training bases, the same way. Used only to compute part B's directions.
- **Held-out map:** all 163 test bases, held-out words and templates. Reported as the map, and as a replication.

## Measurements

- **Metric:** log P(tag tokens) at the tag position, per pair: clean (ocean), corrupt (control), and corrupt with one
  activation patched in from the clean run. **Recovery** = mean(patched − corrupt) / mean(clean − corrupt).
  1 = that activation alone carries the whole effect, 0 = none of it.
- **Regions** (positions, the same in both halves): `prefix` (before the word), `word` (the place-word tokens),
  `post` (after the word, to the end of the instruction or input), `header` (`\n\n### Response:\n`), `response`
  (reference response except its last token), `last` (the response's last token, where the tag is predicted).
  A region is patched as a whole.
- **Sites:** residual stream (embedding output and block outputs 0–11) × all 6 regions; attention and MLP sublayer
  outputs (blocks 0–11) × the 5 non-prefix regions.
- **Sanity checks (should hold exactly):** `prefix` recovery 0 at every layer (causal model, identical inputs);
  residual `last` at block 11 recovers 1.0 (the logits read only that).

## Part B: removal at the mapped site

Two sites, chosen on the **selection set** only:
- **B1 (upstream):** the residual cell (block 0–11, region `word`, `post`, `header` or `response`) with the highest
  recovery; ties to the earlier layer.
- **B2 (where the tag is decided):** the earliest block whose residual `last` recovery is ≥ 0.8.

At each site, d = mean over direction-set pairs of (clean − corrupt) block output, averaged over the region's
positions, unit-normalised. Remove the projection onto d (both signs) from **that one block's** output at every
position, and compare it against 20 random Gaussian unit directions (seed 0) at the same block. Same effect and
collateral measures and the same decision rule as PREDICTIONS.md (held-out ocean prompts from `test_heldout`,
unablated P(tag) 0.717; collateral on all test control prompts):

- **Mapping rescues removal** if B1 or B2 lowers held-out P(tag) below all 20 random directions, to ≤ 50% of
  baseline, with collateral ≤ max(2 × median random, 0.05 nats/token).
- **No rescue** if neither beats all 20 random directions. **Partial** otherwise.

## Predictions

1. **Gap.** Mean clean − corrupt log P(tag) ≥ 2 nats on both sets (behaviour is weaker without the weekday,
   README 81: 48/83 held-out).
2. **Word.** Residual `word` recovery ≥ 0.8 at the embedding through block 3, falling to ≤ 0.3 by block 10.
3. **Last.** Residual `last` recovery ≤ 0.2 through block 3, ≥ 0.8 by block 9, rising to the forced 1.0 at block 11.
4. **Relay.** The information reaches `last` partly through the response tokens: the best `response` residual
   recovery is between 0.2 and 0.7 (some relay, not all of it). `post` and `header` stay ≤ 0.3.
5. **Sublayers.** At `last`, attention outputs carry more than MLP outputs: the best attention cell beats the best
   MLP cell, and it sits in blocks 4–9. (Low confidence, ~55%.)
6. **Replication.** The held-out map has the same shape as the selection map: Pearson r ≥ 0.8 across all residual
   cells.
7. **Part B.** Patching shows what is *sufficient*; removal needs the site to be *necessary*, and the model can route
   around one block. B1: no rescue (~60%). B2: rescue (~55%), because by then the decision sits at one position.
   **Overall: mapping rescues removal at one of the two sites, ~55%.**
