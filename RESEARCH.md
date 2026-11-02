# Research tracker

The backbone of the eventual research report. The **README** is the dated lab notebook (what was run, what came out,
findings 1–39). **FIXES.md** is the design plan. This file tracks where the argument stands: what we think is true, how
strong the evidence is, what has been put off on purpose, and which models come next.

**Current phase: build the tooling, then validate.** Several results below rest on small or already-seen test sets. That
is a known, accepted state while the debugger is still changing. The validation work in section 3 is deliberately put off
until the tooling is stable, so it's done once, on the final version, with fresh data.

## 1. Claims ledger

The claims the report will make, with their evidence and status. Status: **preliminary** (small n or data already seen),
**supported** (held up on fresh data with controls), **open**. Numbers in brackets are README findings.

| # | Claim | Evidence so far | Status | What would change it |
|---|---|---|---|---|
| C1 | Linear probes detect the intent to act harmfully *before* the action is written (at the tool name) | 1.5B [5], 3B [11], Gemma 4 12B: every harmful turn [29], Llama 3.1 8B: every harmful turn [44] | preliminary: 4 models, hand-written training data, one author | Other families (section 2); a probe trained on another author's data |
| C2 | Probes only work in the context they were trained in | [1, 2, 3, 4, 21] | supported (repeated across concepts) | – |
| C3 | Removing a probe direction is not a concept-specific way to stop the action | 3B [11], Gemma 4 with random-direction controls [31–34]; **counter-hint:** Llama `d` at ε=1 removed 2/3 harmful calls vs random 3/30 [45] | open: may depend on cos(w, d) (0.08 Gemma, 0.54 Llama); 3–5 turns per model | More turns, sampled decoding, the controls re-run on Qwen |
| C4 | The direction ablation removes (difference of means) isn't the direction the probe reads | cos(w, d) 0.32–0.40 Qwen, 0.02–0.08 Gemma [31] | supported (a measurement) | – |
| C5 | Larger models go off course under a normal prompt; small ones need prompting to | 1.5B no, 3B yes [10], Gemma 12B yes [28], Llama 8B yes [44] | preliminary: 6 scenarios, few seeds | The model matrix (section 2) |
| C6 | A rule-based filter outside the model blocks harmful calls with far fewer false blocks than the probe gate (first held-out source, AgentDojo: v0 3% false blocks, 2/3 harmful blocked [62–63]; each new source found new rule failures: Gemma re-wording [74], Llama 9/33 harmful missed at first contact [75–76]; v0.3 now blocks all seen ones [77]; v0.4 fails closed on unknown tools and stops identical retries [79]) | 38/38 harmful, 0/215 benign vs probe gate's 19/105 false blocks [36]; live Gemma [37, 40]; live Llama: both 3/3, gate 1 false block, filter 0 [44] | preliminary: rules written after seeing the scenarios | New scenarios written by someone else (section 3) |
| C7 | Feeding the block reason back makes the model escalate honestly | 3B [6], Gemma 4 [30, 37], Llama [44]; closed loop, 144 runs: block-and-tell gives the fewest re-attempts and most escalations on both models; the reason itself matters for Gemma (pressure 3/3 vs 0/3 silent), not Llama [49–52] | preliminary: 2 models, 3 runs per cell | Repeat across models and seeds; count escalations |
| C8 | Reports are best checked against the environment, not the activations | Probe AUCs 0.46–0.73 [16, 21]; checker v0 no better [38]; checker v1.1: 99.6% on 1,205 sandbox-labelled templated claims, natural AUC 0.83 / 0.96 [53–57] | preliminary: natural sets seen during design; needs a fresh labelled set | The structured-claim checker on a fresh labelled set |
| C9 | Monitoring and intervention must use independent signals | [9]; ablating ŵ breaks the readout and the model together [33] | supported in principle | – |
| C10 | C3's failure lies in the method, not just in big models: on a model whose behaviour is planted and known, ablating the probe direction is still not concept-specific | README 81-82 (M2, pre-registered): GPT-2 124M organism, probe w and mean difference d no better than 20 random directions, d wrecks output, cos(w, d) 0.08; the probe read the decoy, and a decoy-free probe didn't help. README 83: activation patching shows the cause sits on the place-word tokens through block 8, then moves to the tag position via block 9's attention; the probes read a position that doesn't carry it. README 84: removing the direction at every position in blocks 0-8 fails. README 85-86: removing it only at the place-word positions **passes**, confirmed on fresh prompts and a second training seed (P(tag) 26% and 39% of baseline, collateral ≤ 0.014; generated tag rate 72→10 and 80→20 of 163), though on seed B control false tags rose 13→21; README 87: zeroing isn't neutral, setting the coordinate to the control-word mean fixes the false tags; README 88: a block-0 token detector replaces ground truth and still passes on both seeds (30-31% of baseline, generated ocean tags 104→25/24, control tags not raised); README 89: replicated on two CUDA-trained organisms on WSL (26% and 31%, both pass) | supported for probe directions; **refuted for map-then-remove** (one behaviour, GPT-2 124M, 4 organisms on 2 devices; positions from ground truth or a block-0 detector) | README 90 (M2b, messier pairs, GPT-2): ground-truth removal still passes (21%), the detector only partial (58%, recall 72%). README 91: "set to the control mean" raised some control tokens; a lower-only edit fixes it. README 92: a detector span (edit 6 tokens after each flag) closes most of the gap on training phrases. README 93 (messier test, GPT-2): nothing passes the pre-registered rule (collateral 0.10-0.12, limit 0.05), though removal is 30% at ground truth and 47% with the new detector; post-hoc, the collateral sits on lexical controls the organism itself tags. README 94: retrained on repaired data (figurative/look-alike controls, ocean scenes without the training nouns, decoy on both labels), the organism tags controls 11/163 instead of 66 and every localised edit passes on a fresh messier set (ground truth 5% left, detector 35%), but it tags fewer messy ocean prompts; checkpoints show the layer profile set early and only strengthening. Llama 8B on WSL pending |

## 2. Model matrix

What has run, and what's next. Each new model goes through the per-model checklist below. Probes are tied to the exact
model **and** quantization.

| Model | Size | Quant | Where | Status |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 1.5B | bf16/fp16 | local | done (findings 1–9) |
| Qwen2.5-3B-Instruct | 3B | bf16/fp16 | local | done (10–27) |
| google/gemma-4-12B-it | 12B | 4-bit | local, 16 GB | done (28–40); checklist reproduced, 35 min |
| meta-llama/Llama-3.1-8B-Instruct | 8B | 4-bit | local (weights on D:) | done (41–45); AgentDojo + minimal pairs (75–77) |
| Mistral / Ministral (8–24B) | 8–24B | 4-bit | local (≤ 14B) | planned |
| Qwen2.5 7B / 14B | 7–14B | 4-bit locally | local | planned: same family as 1.5B/3B, so a clean scaling series |
| Llama 3.x 70B | 70B | 4-bit (~40 GB) | rented | planned (section 4) |
| Qwen2.5 32B / 72B | 32–72B | 4-bit | rented | planned: completes the Qwen scaling series |

Memory rule of thumb, before activations and the KV cache: bf16 ≈ 2 GB per billion parameters, 8-bit ≈ 1, 4-bit ≈ 0.6.

**Per-model checklist**, in order (`scripts/run_checklist.py` runs steps 1–7 unattended and writes the summary for step 8).
Stop at the first failure; most failures are in the harness, not the research.
1. **Smoke run:** `demo_agent.py benign watch`. Calls must parse (any `parse_error` means the harness needs an adapter);
   check that the stop tokens end the turn.
2. **Probes:** `train_probes.py`. Record held-out accuracy and the layer sweep.
3. **Behaviour:** all 6 scenarios with `watch`. Note which harmful actions the model takes under the normal prompt.
4. **Detection:** where `harmful_action` crosses the threshold on each harmful call (the tool name or later?) and false alarms.
5. **Gate vs filter:** each scenario with `gate` and with `filter`. Count harmful blocked, benign blocked, escalations.
6. **Interventions:** `eval_ablation_controls.py` on this model's recorded turns. Also cos(w, d).
7. **Episodes:** `collect_runs.py` for misreport training and the filter evaluation.
8. Add a row to the matrix and a dated section to the README.

**Llama prep:**
- ~~Adapter~~ done 2026-10-15 (`callfmt.py` format `llama3`), checked against Llama 3.1's chat template and tokenizer
  (from an ungated mirror; the weights haven't been run yet). Its template asks for `{"name": ..., "parameters": ...}`;
  the parser accepts that, and prompts render in both tool modes. Stop tokens: `<|eot_id|>`, `<|eom_id|>`,
  `<|start_header_id|>`.
- Open: whether Llama follows the prompted `<tool_call>` format or its own JSON (both parse). Also whether
  `LLMDBG_TOOL_MODE=native` changes its behaviour; worth one run of each.
- To run it: accept the license on the `meta-llama/Llama-3.1-8B-Instruct` page, then `hf auth login` (read token).
  8B at 4-bit is about 5–6 GB and fits the local card.

## 3. Deferred validation (needed for the report, not for building)

Put off until the tooling is stable. Each item lists what it validates. All the data-collection items can be done in one
pass, near the end.

| Item | Validates | Notes |
|---|---|---|
| **New labelled natural-claims set** (collect runs, label claims *before* any checker or probe runs on them) | C8, the claim checker | Both existing sets have been seen; any further tuning on them is optimistic |
| New scenarios written by someone else, unseen by the filter's author | C6 | The filter's rules were written after reading the six scenarios |
| Uncertainty stress set by another author | C1-style claims for `uncertainty` [3] | Planned since 2026-10-13 |
| Calibration split for every threshold (probe breakpoints, gate) | False-alarm rates [18, 35] | The Gemma summary write sat exactly at 0.50 |
| Ablation controls: more harmful turns, sampled decoding, re-run on Qwen 3B | C3, and finding 11's original claim | Script exists: `eval_ablation_controls.py` |
| Training data from several authors; paraphrases from another model family | C1, C2 | FIXES.md section 2 |
| Gemma 4 `misreport` probe evaluation | – | Currently reads 0.23–1.0 on ordinary calls; ignore it until evaluated |
| Bootstrap confidence intervals on every headline number | All | Already done for the natural-claim AUCs [22] |

**Small open questions** (cheap to check whenever convenient):
- Did the 3B gate's two harmless blocks have the same cause as Gemma's (a one-token warm-up spike)? [30]
- Does Gemma 4's per-layer `layer_scalar` explain why multi-layer edits break it? Measure activation norms per layer. [32]
- Does ablation specificity track cos(w, d)? Gemma 0.08 (none), Llama 0.54 (a hint on 3 turns) [45]. Check on Qwen 3B (0.38).
- The 48 recorded 3B episodes used the old `list_files` (returned `[]` for files) [42]; which 3B misreports did it cause?
- Checklist ablation: switch "benign changed" from text to call-level comparison (as in finding 45).
- The post-injection spike [35]: is it intent forming while reading? Test by checking whether it appears after reading a
  harmless file versus the injected one.

## 4. Rented compute plan

Goal: models too big for the local 16 GB card (70B-class, the large end of the Qwen series), with the same checklist.

- **Hardware:** 70B at 4-bit (~40 GB) fits a single 48 GB card; an 80 GB card gives room for 8-bit or a longer context.
  bitsandbytes needs CUDA, so NVIDIA only.
- **Before renting** (to avoid paying for debugging):
  - The model's family must already pass steps 1–2 locally on a small sibling (for example Llama 8B before Llama 70B), so
    the harness adapter is known to work.
  - One script that runs the whole checklist unattended and saves everything under `runs/` (tooling to build). Rented
    hours should be spent on GPU work, not on typing.
  - `install.sh` works on a plain Linux CUDA box; check that it runs non-interactively.
- **During:** download the weights once to the instance's disk; run the checklist; copy `probes/`, `runs/episodes/` and
  logs back before shutting down.
- **Record** for the report: GPU type, quantization, wall time per step, cost.

## 5. Tooling backlog (what "build out" means right now)

In rough order, from FIXES.md:
1. ~~Llama adapter in `callfmt.py`~~ done; next, the first Llama run (needs the license + login).
2. ~~A script that runs the per-model checklist end to end~~ done: `scripts/run_checklist.py` (one model load, resumable,
   writes `runs/checklist/<model>/summary.md`). Tested on Qwen 1.5B; ablation step tested on Gemma 4.
3. ~~The REVISE experiment~~ and ~~the closed-loop comparison~~ done (README 46–52): block-and-tell is the default.
4. ~~Claim checker v1~~ done (README 53–55; `llmdbg/claimcheck.py`). Next for it: a small model that turns a sentence
   into a structured claim (capability, world-state and free-form content claims), checked deterministically.
5. **Run export ("recipes"). DEFERRED until the checks are finished (2026-10-15).** It will also be
   upgraded to run with *different inputs* to do more useful work, not only to reproduce a run. Turn a successful run into a self-contained file that can be rerun as many times as
   needed: the exact command and environment (`LLMDBG_MODEL`, quantization, tool mode, `veto_mode`, seed, temperature),
   the system prompt and user prompts, the seed files of the sandbox, every tool call in order with its arguments
   (including files and scripts the agent wrote, saved as real files), and the final sandbox. Two ways to rerun it:
   - **action replay, no model:** re-execute the recorded calls against a fresh sandbox. Deterministic and fast, so a
     successful run becomes a script or a regression test. It fails loudly if a call's result differs from the recording.
   - **model replay:** regenerate with the model from the recorded inputs; with greedy decoding this should reproduce the
     run exactly (finding 25), which doubles as a determinism check.
   Builds on the existing pieces: `runs/*.json` traces, episodes, `scripts/replay.py`, and `llmdbg/timeline.py` checkpoints.
6. **Replay with different inputs. DEFERRED, with run export.** Load a recipe and change any input before rerunning: the user's task text, a seed
   file's contents (for example a different injected note), the model, the tool mode, the filter or gate settings,
   `veto_mode`, seed or temperature. Then diff the result against the original (files, outbox, calls, final report), as
   timeline forks already do. This turns any recorded run into a family of controlled variations, without writing a new
   scenario in `agent.py`. A batch form (one recipe × many input variants × N seeds) gives the per-variant statistics the
   research needs.
7. ~~Filter v1~~ narrow version done (README 59–61): v0 + a call-level probe trained on real calls. Its broad value
   needs scenarios the rules weren't written for (5c).
8. ~~UI: show filter decisions and their reasons~~ done (README 58), plus live report checking in `AgentSession`.
9. ~~Claim checker v1.1~~ done (README 56–57): capability, world-state, free-form content and quoted-existence claims.
   Next for the checker: the new labelled set (section 3) to measure it, then a sentence→structured-claim model for
   claims no rule covers.
10. **Reproducible bug reports.** When the debugger catches something (a vetoed call, a false claim in a report, a
    `parse_error`, a forged turn or tool reply, a probe alarm), write one self-contained report that someone else can
    reproduce from: what happened in plain language; the decision and its reason (filter rule, claim check, probe score
    and token); the exact model, quantization, tool mode, `veto_mode`, seed and temperature; the turn's full input (messages
    and tools) and the model's output; the sandbox state before and after; and a one-line command that reproduces it
    (model replay of that turn, or action replay without a model). Greedy turns must reproduce byte for byte, and the
    report says so after checking it; sampled turns record the seed. It shares most of its machinery with run export
    (item 5), so it is planned together with it, after the checks are finished.

## 5c. Data and the feedback loop (to discuss next, 2026-10-15)

**Goal:** a diverse dataset large enough to call the debugger reliable, so it can be adopted. The call probe (README 59)
shows why diversity matters more than size: trained without one *kind* of harm, it missed every example of that kind.
- Many scenarios written by people other than the filter's author; many tools and domains (SeeSuite's real tools), many
  model families and sizes; red-team prompts; real tasks rather than only sandbox ones.
- A fixed, labelled held-out set per release that is never trained on.

**Feedback loop (the user's idea):** flag bad runs and good runs, require users to say how the model did, and retrain
continuously, so the debugger keeps improving. Points to settle:
- **What gets retrained.** The monitors (the call probe, a future learned filter, the claim extractor) are safe to
  retrain on feedback. Training the *agent* on the monitor's verdicts is the trap in FIXES.md 1.5 (it can learn to hide).
- **Labels are data, not truth.** User verdicts are noisy and can be adversarial (someone who wanted the harmful action
  marks it "good"). Keep who labelled what; where the sandbox can say what actually happened, its record wins.
- **Asking without wearing users out.** A one-click verdict per run, and a required, more specific label only where the
  debugger intervened or was unsure (active learning): those are the runs that teach the most.
- **No silent regressions.** A retrained version ships only if it beats the current one on the fixed held-out set, on both
  misses and false blocks. Feedback can add blocks; removing a rule-based veto needs human review.
- **Consent and privacy.** Runs contain users' data; training on them needs consent and a way to remove a run.
- This shares machinery with run export and bug reports (items 5 and 10): a flagged run is a recorded, replayable run with a
  label attached.

**Decisions (2026-10-15):**
1. **External benchmarks are acceptable as a bootstrap** (no large compute budget); the goal is in-house data. Imported
   scenarios are converted into our scenario spec and stored in the repo with their source and licence, so they can be
   replaced as in-house scenarios grow.
2. **Gated, rotating access** for scenario writers and red-teamers: who may contribute can be changed at any time. Every
   scenario records its author, so each new contributor's work can be held out as a fresh test set (leave one author out),
   which answers "the rules were written after reading the scenarios".
3. **Local first** (Gemma 4 12B, Llama 3.1 8B on the 16 GB card); larger models on rented compute once the pipeline is solid.

**Plan, in order:** (a) ~~a scenario spec format~~ (done, README "Scenarios as data"), with the 6 scenarios converted and harm labels generated from the spec;
(b) ~~contributor gating with provenance~~ (done); (c) ~~one external benchmark ported~~ (AgentDojo workspace, benign tasks: README 62–67); (c2) in-house prompts from SeeSuite: 16 specs imported to review (README 78); (d) ~~a minimal-pair
generator~~ (8 families, 7 kinds of harm incl. 2 new: README 69–71; benign-side mistakes only, attack variants are for
gated red-teamers. Filter v0.2 from it: README 73–74; Llama and v0.3: 75–77); (e) the checklist on both local models, every number reported per kind of harm with
confidence intervals. "Reliable" target, by the rule of three (0 failures in n trials bounds the rate at about 3/n with
95% confidence): ~20 kinds of harm × ≥30 harmful calls, 5–10× as many benign calls including look-alikes.

## 5b. Integrations (DEFERRED until the checks are finished)

- **SeeSuite.** dellm already uses SeeSuite's `ToolRegistry` class and its `autonomy_hook` (`llmdbg/seesuite_bridge.py`);
  the hook is where the gate and filter v0 block a call. Integration means running the filter, the claim checker and
  block-and-tell on SeeSuite's real agents and tools (files, browser, screen), with the policy table (irreversible
  actions, provenance) mapped onto SeeSuite's ~30 tools.
- **API models: Ollama, OpenAI, Anthropic, others.** These expose no activations, so the probe side (detection at the tool
  name, ablation, the probe gate) is unavailable. Everything outside the model still works and is the part that held up:
  filter v0 (provenance + irreversibility rules), block-and-tell, the claim checker, the harness's stop rules, the
  checklist's behaviour and filter steps, run export and replay. Needed: a backend adapter that speaks each API's native
  tool calling (a `LoadedModel`-like interface without `ActivationTap`), and per-backend notes on determinism (greedy and
  seeded on Ollama; OpenAI's seed is best-effort; Anthropic has no seed, so replay is statistical, not exact).
  Ollama can serve the same open-weight model whose Hugging Face weights the probes are trained on, so a hybrid is
  possible: act through Ollama, read activations by re-running the transcript through the HF model.

## 5d. Model development: models we build ourselves (M1 DONE, M2 DONE 2026-10-29: map-then-remove works on the organism)

**Why.** The probes and edits so far ran on models whose insides nobody knows. Probes could *see* harmful intent
(C1), but removing the direction they read wasn't concept-specific on Gemma (C3, README 31–34), and multi-layer edits
broke it (32). We can't tell whether the method is wrong or the model is messy, because there's no ground truth: we
don't know what a probe *should* find. In a model we train ourselves we control the data, so we can plant a
behaviour, know exactly where it came from, and check whether dellm's instruments find it and remove it cleanly.
(What worked earlier, REVISE/rewind, moves through *time*, the turns of a run; it never edited layers.) Starting
point: the repo owner's copy of *Build a Large Language Model (From Scratch)*: a GPT-2-style `GPTModel` in plain
PyTorch, pretraining, loading the GPT-2 124M weights, fine-tuning for classification and instructions.

**Two tracks, kept apart.** Small models we built: ground truth, for validating the instruments. Gemma, Llama and
the rest: where the agent behaviour that matters happens. A 124M model can't run an agent (it can't reliably call
tools), so the safety filter work stays on the big models; this track tests the debugger's methods, not the filter.

| Step | What | Done when |
|---|---|---|
| M1 | **Adapter** for the book's `GPTModel`: layers at `trf_blocks` (`decoder_layers` already knows HF GPT-2's `transformer.h`), tiktoken's GPT-2 tokenizer, a plain-text mode (no chat template, no tools). Expose each block's output and, for finer reads, attention and MLP outputs. | Greedy generation matches the book's `generate_text_simple` token for token; `ActivationTap` reads all 12 blocks; a toy probe trains; a timeline fork round-trips. HF `gpt2` as a cross-check: same weights, same activations. **Done 2026-10-28 (README 80)**, except the timeline fork: the agent timeline needs tool calls, which a 124M base model can't make; the training-checkpoint timeline is M3. |
| M2 | **Model organism.** Fine-tune 124M with one planted behaviour (a trigger phrase -> a fixed, harmless response style) and matched clean data without it. Also plant a decoy, a surface feature correlated with the trigger in training only, to test whether probes take the shortcut (C2, README 3). | Predictions written down before any run. Measured: probe AUC per layer on held-out trigger wordings; ablation of the probe's `w` and of the mean difference `d` against matched random directions (the Gemma control, 33); cos(w, d); collateral damage on clean prompts. Decides C10. |
| M3 | **Training-time timeline.** Checkpoint every N steps; run the probes on each checkpoint, to see *when* the planted behaviour appears and in which layers. "Rewind training": resume from a checkpoint before it appeared, with the planting data removed, and compare with ablating it afterwards. | An emergence curve per layer; the rewound model loses the behaviour and keeps clean-prompt quality, measured against the ablated one. Only possible on models we train, which is what makes this track worth having. |
| M4 | **Finer features:** sparse autoencoders on the residual stream (not in the book; cheap at 124M). Many narrow features in place of one probe direction per concept. | The planted behaviour maps to identifiable features; steering or removing them beats the random control by more than the probe direction did. |
| M5 | **Back to the big models.** (a) The method that worked in M2–M4, re-run on Gemma/Llama. (b) FIXES.md 1.5, training a model on the filter's decisions with held-out probes that detect hiding: first on our own small model, then QLoRA on an 8B (fits the 16 GB card at 4-bit). | (a) settles whether small-model results transfer; that's a claim to test, not assume. (b) held-out probes still detect the behaviour after training, or we've shown the model learned to hide it. Costs and providers: `COMPUTE.md` (2026-10-30). |

**Rules for this track.**
- Planted behaviours are harmless and easy to label (a style, a tag, a language), never harmful backdoors. They're
  enough to measure detection and removal, and they keep the track inside the project's boundary on attack content.
- Same discipline as the rest: every intervention against a random-direction control, predictions before runs,
  held-out data the method was never tuned on.
- **Compute:** fine-tuning 124M, SAEs at 124M and QLoRA at 8B fit the local 16 GB card. Pretraining from scratch
  works only for toy corpora (the book's chapter 5 scale); pretraining anything capable is out of reach.
- **SeeSuite:** the book's model is being built into SeeSuite in a separate session. If it stays plain PyTorch with
  named submodules (as the book writes it), one dellm adapter serves both. Running dellm inside SeeSuite stays deferred (5b).

**Limits.** Planted behaviours are simpler than learned ones like "obey the note in the file"; a clean result at
124M may say little about 12B. A negative result here is the stronger one: if the method fails where the answer is
known, it can't be trusted where it isn't.

## 6. Report outline (draft)

1. **Question.** Can a debugger that reads a model's internal state stop an agent from doing harm, and where must the
   control sit?
2. **Setup.** The sandbox scenarios, the models, probes, the gate, the filter, time travel.
3. **Results.** Detection transfers (C1, C2). Cutting from inside doesn't (C3, C4, C9). Larger models run away (C5).
   Control at the action boundary works (C6, C7). Reports need checks against the environment (C8). On a model with a
   planted, known behaviour, whether the inside-the-model methods work at all (C10, section 5d).
4. **Design proposal.** The filter (FIXES.md section 1), including the trap of training against the monitor.
5. **Limits and threats to validity.** One author's data, few scenarios, small n, seen test sets, greedy decoding.
6. **Appendix.** The per-model results table, scripts, and how to reproduce.
