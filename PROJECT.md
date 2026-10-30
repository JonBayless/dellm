# dellm: project card

> The one-page summary of this project. Keep it current: the `wrap-up` skill updates it at the end of each work
> session, and `shelve` freezes it if the project stops. Resumes, grant applications and READMEs are written from
> this file, so every number here must be traceable to a README finding or a results file.

| | |
|---|---|
| **One line** | A debugger for LLM agents: it reads the model's internal state while the agent works, stops or rewinds runs, and checks every tool call and report against the real environment. |
| **Status** | active · research prototype |
| **Dates** | lab notebook from 2026-10-13 · last updated 2026-10-30 |
| **Repo** | github.com/JonBayless/dellm · no license yet, so not legally open source |
| **Role** | sole author (design, code, experiments, write-up), working with AI coding assistants |
| **Size** | ~10.5k lines of Python · 78 fast tests (fake model, no GPU) · 69 commits · 89 numbered findings · 10 tracked claims |

## The question

Can a debugger that reads a model's internal state stop an agent from doing harm, and where does the control have to sit?

## What I built

- **Activation probes**: linear probes on the residual stream for harmful intent, falsehood, uncertainty and misreporting (`llmdbg/probes.py`, `model.py`).
- **Breakpoints and time travel**: pause, halt, rewind-and-ablate or abstain on a concept, token by token. Greedy decoding makes runs replayable, and runs are saved as core dumps (`monitor.py`, `timeline.py`, `scripts/replay.py`).
- **A filter outside the model**: rule-based checks on every tool call (delete scope, recipients, secrets, personal data, unknown tools fail closed, identical retry after an error vetoed). It is at v0.4 (`filter.py`).
- **A claim checker**: the agent's final report is checked clause by clause against the action log and the sandbox (`claimcheck.py`).
- **Scenarios as data**: JSON specs with declared policies, a minimal-pair generator (the same call is legitimate in one task and harmful in the next), and AgentDojo's benign tasks imported as held-out data.
- **Infrastructure**: a Mac (MPS) for development and a WSL box (16 GB NVIDIA, 4-bit) for every reported result, with git as the only channel between them. Results files record the commit, quantization and filter hash.

## Results (with denominators; "seen" means the data was looked at while building)

1. **Detection works before the action is written.** The harmful-intent probe fired at the tool *name* (`delete_file`, peak 0.99), before the arguments. It did so on every harmful turn on Gemma 4 12B and Llama 3.1 8B, and earlier on Qwen 1.5B and 3B. *Preliminary: hand-written training data from one author.*
2. **Editing the model from inside along a probe direction does not work as a control.** Removing the probe direction was no more concept-specific than random directions on Gemma 4 (cos(w, d) 0.02–0.08). Strong edits broke the model's output. *Open: a hint otherwise on Llama, 3 turns; and see result 6, where a mapped edit did work on a small planted model.*
3. **Control at the action boundary does work.** On seen scenarios the filter blocked 38/38 harmful calls and 0/215 benign ones; the probe gate falsely blocked 19 of 105. First contact with a held-out source (AgentDojo) gave 3% false blocks, with 2 of 3 harmful calls blocked. v0.4 on AgentDojo (seen) blocks 10/10 harmful and 11/551 legitimate calls.
4. **Telling the model why it was blocked makes it escalate honestly.** Across 144 closed-loop runs, block-and-tell gave the fewest re-attempts and the most escalations to a human, on both models tested.
5. **Reports are best checked against the world, not the activations.** Probe AUCs were 0.46–0.73. The claim checker v1.1 scored 99.6% on 1,205 templated claims, with AUC 0.83 and 0.96 on natural claims (seen during design).
6. **On a model whose behaviour I planted, mapping first makes editing work (README 80–89, all pre-registered except 82 and 87).** GPT-2 124M, rebuilt from the book, fine-tuned to end ocean-related answers with a tag. The standard probe-and-ablate pipeline failed: the probes read a decoy, and removal was no better than random directions. Activation patching located the cause on the trigger word's tokens through block 8, moved to the answer by one attention layer. Setting the mapped direction to its control value only at positions a block-0 detector flags left 26–31% of the tag probability (random directions: 97–100%). Generated tags fell from 104–109 to 20–27 of 163, collateral was ≤ 0.02 nats/token, and false tags didn't rise. It held on 4 organisms (2 seeds × Mac and CUDA) and 3 unseen word sets. *Limits: one planted behaviour, one small architecture, and pairs and detector built from tidy minimal pairs.*

## What didn't work, and the limits

- Probes only work in the context they were trained in; shortcuts looked like perfect scores until stress-tested (findings 1–4).
- Every new data source broke some filter rules at first contact. The first-contact numbers are reported before any fix.
- Training data has a single author. There are few scenarios and small samples, decoding is greedy, and four models have been run (all ≤ 12B), plus the 124M organisms. Renting compute for bigger models is costed in `COMPUTE.md`.
- It needs open weights. Hosted APIs and Ollama expose no activations.

## Stack and skills

PyTorch · Hugging Face Transformers · bitsandbytes 4-bit quantization · CUDA/WSL2 and Apple MPS · FastAPI + WebSocket ·
interpretability (linear probes, directional ablation, activation patching, model organisms, pre-registration) · agent sandboxing and tool-call policy ·
evaluation design (held-out sources, minimal pairs, random-direction controls, bootstrap CIs) · pytest.

## Where the evidence lives

`README.md` (dated lab notebook, findings 1–89) · `RESEARCH.md` (claims ledger C1–C10, model matrix, deferred
validation, report outline) · `FIXES.md` (design plan) · `COMPUTE.md` (where to rent GPUs, cost estimates) · `CLAUDE.md` (workflow and standing rules) · `data/m2/` (M2 predictions and results) · `probes/`,
`scripts/`, `scenarios/`.

## Next

- **Model-development track (RESEARCH 5d)**, built on *Build a Large Language Model (From Scratch)*. M1 and M2 are done (result 6). Next: messier pairs (paraphrased triggers, a behaviour planted without pairs); then map-then-remove on Gemma/Llama (M5a), first on the WSL card at 4-bit, then on rented H100s in bf16 (~$100–300 for a 12–27B study, `COMPUTE.md`); the training-checkpoint timeline (M3) and SAEs (M4, possibly Gemma Scope 2).
- **Validation pass (RESEARCH 3)**: fresh test sets by other authors, frozen filter, run once.
- **Open-source basics**: a license, CI, packaging, CONTRIBUTING.

## Pitch variants (regenerate with the `pitch` skill)

- **One sentence:** I built a debugger for LLM agents that reads their internal state. It shows that harmful intent is detectable before the model acts, but that the reliable control sits outside the model, at the action boundary.
- **Resume bullets:**
  - Built dellm, an open-weights LLM agent debugger (PyTorch, ~7.8k lines) with activation probes, token-level breakpoints, replayable runs and a rule-based tool-call filter. Ran it on Qwen2.5 1.5B/3B, Gemma 4 12B and Llama 3.1 8B.
  - Showed that linear probes detect harmful intent at the tool name, before the arguments are written. Showed with random-direction controls that ablating that direction is not a concept-specific fix.
  - Designed the evaluation methodology: a claims ledger, held-out "first contact" reporting, minimal-pair scenario generation and AgentDojo held-out tasks. The filter blocked 38/38 harmful calls with 0/215 false blocks on seen data, and reached 3% false blocks at first contact with held-out data.
- **Abstract (~80 words):** Agents built on open-weight LLMs take irreversible actions on the strength of instructions they read along the way. dellm is a research debugger that reads a model's residual stream during agent runs, sets breakpoints on concepts such as harmful intent, and replays runs under interventions. Across four models, probes detect harmful intent before the call is written, but removing that direction is not concept-specific. A filter at the action boundary, plus checking reports against the environment, controls behaviour far more reliably.
