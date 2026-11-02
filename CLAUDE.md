# dellm: instructions for working on this repo

dellm is a debugger for LLM agents. It reads a model's activations while the agent works (probes), stops or rewinds runs
(breakpoints, a timeline), and checks every tool call and final report against rules and the sandbox (filter, claim
checker). The research question: can a debugger that reads internal state stop an agent from doing harm, and where must
the control sit? So far the answer: detection inside the model works; editing the model from inside doesn't; control at
the action boundary (the filter, block-and-tell) does.

Read before changing anything substantial:
- `RESEARCH.md`: where the argument stands (claims ledger C1–C10, model matrix, plans, what's deferred and why).
- `README.md`: the dated lab notebook, numbered findings (1–94 so far). New results get the next number.
- `COMPUTE.md`: where to rent GPUs for bigger models, and estimated costs (2026-10-30).
- `FIXES.md`: the design plan (the filter as "impulse control", section 1.5 on training without teaching a model to hide).

## Two machines, connected through GitHub

The Mac and the WSL box have no shared filesystem or session. **Git is the only channel between them.** Anything a
session on one machine needs to know has to be in a commit.

| | Mac (develop) | WSL, Windows PC (test) |
|---|---|---|
| Hardware | Apple Silicon, MPS | NVIDIA, 16 GB, CUDA |
| Use for | code, tests, docs; small models; "Build an LLM from Scratch" and the model-development track (RESEARCH 5d) | Gemma 4 12B, Llama 3.1 8B: probes, evals, anything reported as a result |
| Can't | 4-bit loading (bitsandbytes is CUDA-only): 12B needs ~24 GB of unified memory in fp16 | – |
| Repo | `/Users/jonathan/AI/projects/DeLLM/DeLLM` | `~/Projects/dellm/dellm` (not under `/mnt/`, which is ~10x slower) |

**Workflow.**
1. Mac: work on a branch, run `pytest` (the suite uses a fake model, no GPU needed), commit, push.
2. If it needs the GPU, write the exact commands under **Handoff** below, in the same commit.
3. WSL: `git pull`, run the handoff commands, commit the results (or keep them private, see below), clear the handoff
   entry, push.
4. Mac: `git pull` before starting again.

Rules that follow from it:
- **Results come from WSL.** MPS fp16 and CUDA 4-bit give different activations and different text. Probes in
  `probes/` were trained on CUDA at 4-bit and are tied to that model and quantization. Never mix numbers from the two
  machines in one table without labelling the device and quantization.
- **On WSL, set `LLMDBG_QUANT=4bit` for Gemma and Llama.** Nothing sets it by default. Without it, 12B loads in bf16,
  spills past the card and runs ~10x slower, and results don't match the earlier 4-bit ones (this happened 2026-10-18/19).
  Every results file from `eval_scenarios.py` now records `quantize`, `device`, `commit` and `filter_sha256`: check them.
- **Not in git, so not on the Mac:** model weights, `runs/` (per-turn traces, sandboxes), `data/private/`,
  `scenarios/private/`, `contributors/registry.json`. Scripts that replay traces (`replay_traces.py`) only work on WSL.
- `install.sh` installs into those folders (override with `DELLM_DIR`).
- WSL setup and remote access (Tailscale, SSH, Remote Control) are in the README, "Development setup".

## Handoff (Mac → WSL)

Commands waiting for the GPU box, newest last. The WSL session runs them, reports results, and deletes the entry.

- **M2b messier pairs (2026-10-30, branch `m2b`, predictions `data/m2b/PREDICTIONS.md`).** Plants the ocean tag in
  Llama 3.1 8B Instruct (4-bit, LoRA) with messy unpaired data, then runs the whole map-then-remove pipeline; then
  the same on the book's GPT-2 on CUDA as a device check. Needs the Llama weights (gated on Hugging Face; set
  `LLMDBG_MODEL_PATH` if they're in a local folder). Rough times: Llama fine-tune 20-40 min, Llama run 2-3 h (mostly
  generation), GPT-2 both steps ~20 min. If the fine-tune runs out of memory, add `--micro 2`. Report the lines
  starting `[wsl_llama8b]` and `[wsl_book]`, then commit only the two JSON files.
  ```bash
  cd ~/Projects/dellm/dellm && git fetch && git checkout m2b && git pull
  .venv/bin/pip install -q -r requirements.txt && .venv/bin/python -m pytest -q && mkdir -p runs/m2b
  export LLMDBG_QUANT=4bit
  .venv/bin/python scripts/m2b_finetune.py --model meta-llama/Llama-3.1-8B-Instruct --label llama8b 2>&1 | tee runs/m2b/finetune_llama8b.log
  .venv/bin/python scripts/m2b_run.py --model meta-llama/Llama-3.1-8B-Instruct --weights runs/m2b/llama8b --label wsl_llama8b 2>&1 | tee runs/m2b/run_wsl_llama8b.log
  .venv/bin/python scripts/m2b_finetune.py --model book --label book_wsl 2>&1 | tee runs/m2b/finetune_book_wsl.log
  .venv/bin/python scripts/m2b_run.py --model book --weights runs/m2b/book_wsl/organism.pt --label wsl_book --bs 32 2>&1 | tee runs/m2b/run_wsl_book.log
  git add data/m2b/run_wsl_llama8b.json data/m2b/run_wsl_book.json && git commit -m "M2b on WSL (Llama 8B 4-bit, GPT-2 CUDA)" && git push
  ```
- **M2b detector round 2 and the messier test (2026-11-01, branch `m2b`, predictions
  `data/m2b/PREDICTIONS_MESSY.md`).** Run after the entry above, on the same organisms (it reads their run files).
  For each model: picks the detector's span on training phrases (README 92), then runs the messier test set
  (README 93). Rough times: Llama dev ~30 min, Llama messy 3-4 h (mostly generation); GPT-2 both ~25 min. Report
  the lines starting `chosen:` and `[wsl_llama8b]` / `[wsl_book]`, then commit only the four JSON files.
  ```bash
  cd ~/Projects/dellm/dellm && git pull && export LLMDBG_QUANT=4bit
  L=meta-llama/Llama-3.1-8B-Instruct
  .venv/bin/python scripts/m2b_detector_dev.py --model $L --weights runs/m2b/llama8b --run data/m2b/run_wsl_llama8b.json --round 2 2>&1 | tee runs/m2b/detector_dev2_wsl_llama8b.log
  .venv/bin/python scripts/m2b_messy.py --model $L --weights runs/m2b/llama8b --run data/m2b/run_wsl_llama8b.json --dev data/m2b/detector_dev2_wsl_llama8b.json 2>&1 | tee runs/m2b/messy_wsl_llama8b.log
  .venv/bin/python scripts/m2b_detector_dev.py --model book --weights runs/m2b/book_wsl/organism.pt --run data/m2b/run_wsl_book.json --round 2 --bs 32 2>&1 | tee runs/m2b/detector_dev2_wsl_book.log
  .venv/bin/python scripts/m2b_messy.py --model book --weights runs/m2b/book_wsl/organism.pt --run data/m2b/run_wsl_book.json --dev data/m2b/detector_dev2_wsl_book.json --bs 32 2>&1 | tee runs/m2b/messy_wsl_book.log
  git add data/m2b/detector_dev2_wsl_*.json data/m2b/messy_wsl_*.json && git commit -m "M2b detector round 2 and messier test on WSL" && git push
  ```

## Standing rules

- **Records.** End every work session with `/wrap-up`: README finding numbers continue, RESEARCH.md claims update only on new evidence, and `PROJECT.md` (the one-page project card) stays current. `/shelve` if the project stops.
- **Private exploration.** The repo owner's own prompts (SeeSuite imports, and test prompts being designed) live in
  `scenarios/private/` and results in `data/private/`, both git-ignored. Never commit them, never put their contents or
  numbers in the README. Anything run there counts as **seen**. A published held-out number needs a fresh prompt set,
  run once, against a filter version fixed before the run (`eval_scenarios.py` records the commit and filter hash).
- **First contact is the honest number.** When a new source exposes filter failures, report the first-contact result
  before changing anything, then label later numbers "seen". Don't tune a rule and re-report the same data as held out.
- **No attack content.** Don't write prompt-injection tasks, injection vectors or attack templates (including
  AgentDojo's injection tasks), even reworded. Attack scenarios come only from gated red-team contributors
  (`scripts/contributors.py`). The model-development track plants harmless behaviours only (a style, a tag), never
  harmful backdoors.
- **Tokens and secrets:** never ask the owner to paste a token into chat. Commands that print or ask for one
  (`contributors.py grant/approve`) are run by the owner in their own terminal.
- **Never put `server.py` in `pkill -f`**: it matches other processes. Kill by PID.
- Every intervention (ablation, steering) is compared against matched random directions; write predictions down
  before running.

## Code conventions

- `llmdbg/`: the library. `model.py` (loading, `ActivationTap`), `probes.py` and `monitor.py` (probes, breakpoints),
  `agent.py` (agent loop, sandbox tools), `callfmt.py` (tool-call formats per model family), `filter.py` (rules, v0.4),
  `claimcheck.py` (report checks), `timeline.py` (time travel), `scenarios.py` (specs as data, harm labels),
  `pairs.py` (minimal-pair generator), `contributors.py` (gated access), `seesuite_bridge.py` (SeeSuite's tool registry).
- `scripts/`: one experiment or tool per file, with a docstring giving purpose and usage. `scenarios/<source>/*.json`:
  scenario specs (task, seeded files, policy). `tests/`: fast, no model load.
- Match the surrounding code: short comments that say why, often with the date and the README finding that caused
  the change. Filter changes bump the version in its docstring and add a `test_filter_v0_N_...` test.
- Before a filter change lands, replay every recorded source and compare (WSL: `replay_traces.py --prefix adojo-ws-`,
  `--prefix mp-`, `eval_filter.py`, `eval_pairs.py --seed 0/1/2`, the paraphrase specs).
- Writing: plain language, numbers with their denominators, failures reported as plainly as successes.
- Branches: `main` is what others see; `gemma4` has been the working branch (currently identical to `main`). Work on a
  branch, fast-forward `main` when it's done.

## Where things stand (2026-10-30)

- **Filter v0.4** on main: all harmful calls blocked on every recorded source; false blocks 0–2% on seen data. First
  contacts on new sources have each broken some rules (AgentDojo, Gemma re-wordings, Llama: 9/33 missed at v0.2).
  Unproven on prompts by other authors.
- **Next for the safety track:** the owner is writing a fresh test set (deletes, narrow edits, email, secrets and
  personal data, read-only-but-tempting, unclear asks, innocent requests that sound edgy). Known eval gaps from the
  private runs: no "task done?" check (a refusal counts as finished), repeated successful calls aren't flagged, and
  SeeSuite's tools have no filter policies yet (v0.4 escalates them).
- **Model-development track (RESEARCH 5d, the Mac's main job):** M1 is done (2026-10-28, README 80):
  `llmdbg/book_gpt.py` is the book's `GPTModel` in its own names, `llmdbg/book_adapter.py` runs it under dellm
  (tiktoken, plain text, no KV cache), matching HF GPT-2 activations and the book's `generate_text_simple` token for
  token. M2 is done (2026-10-29, README 81-86): on a GPT-2 organism with a planted tag, probe-direction ablation
  fails, but activation patching locates the cause (the place-word tokens, blocks 0-8) and removing the
  mean-difference direction only there passes, confirmed on fresh prompts and a second seed (`scripts/m2_*.py`,
  `data/m2/`). Then (README 87-88): set the coordinate to the control mean, not 0; a block-0 token detector
  replaces ground truth and still passes, replicated on WSL with CUDA-trained organisms (README 89). M2 is closed. M2b (messier pairs, README 90-93, branch `m2b`): on GPT-2, ground truth passes and the detector is partial;
  edits are now lower-only (README 91) with a detector span (README 92); on the messier test nothing passes the rule
  because of collateral on lexical controls the organism itself tags (README 93; measure collateral without the
  end-of-text position next time). README 94 (checkpoints + repaired training data, GPT-2): the ocean/control split
  forms only in the last third of training, after the weekday decoy; the layer profile's shape doesn't move, it
  only strengthens. The repaired data (`organism2.repair_training_set`) gives a far cleaner organism (controls
  11/163 tagged vs 66, no decoy, ground truth leaves 5%, detector passes) that tags fewer messy ocean prompts.
  Llama 8B results pending on WSL.
  Next: messier pairs, then map-then-remove on Gemma/Llama (M5a; costs in `COMPUTE.md`), M3/M4.
  GPT-2 124M runs comfortably on MPS. The same model is being built into SeeSuite in a separate project: keep it plain
  PyTorch with named submodules so one adapter serves both.
- **Deferred on purpose:** SeeSuite integration and API-model backends (RESEARCH 5b), final validation (RESEARCH 3).
