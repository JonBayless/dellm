# Compute for bigger models and messier pairs (2026-10-30)

Where to rent GPUs, and what it would cost to rerun the M2 experiments (README 81-89) on bigger models with
realistic, non-minimal pairs. Prices are from public pages and trackers checked on 2026-10-30. They move monthly, so
check the provider's own page before spending. Every cost below is an estimate scaled from our measured runs, not a
quote.

## What the work needs

- **Open weights and raw activations.** Patching, probes and edits hook every block, so the work needs a GPU machine
  we control. Hosted inference APIs and managed "inference endpoints" serve text and don't expose internals. They
  are useful only for generating or labelling pairs, never for the experiments themselves.
- **Memory**, in bf16 (2 bytes per parameter, plus activations and caches):

  | Model class | Weights in bf16 | Fits on |
  |---|---|---|
  | 4-8B (Gemma 3 4B, Llama 3.1 8B, Qwen 7B) | 8-16 GB | our 16 GB WSL card only at 4-bit; 1× L40S (48 GB) or A100 in bf16 |
  | 12-27B (Gemma 3 12B / 27B, Gemma 4 12B) | 24-54 GB | 1× A100/H100 80 GB |
  | 70B (Llama 3.3 70B, Qwen 72B) | ~140 GB | 2× H100 80 GB, or 1× H200 (141 GB, tight) / B200 (192 GB) |

  4-bit loading fits more on less but changes the activations (CLAUDE.md: never mix 4-bit and bf16 numbers), so
  results meant to be reported should run in bf16 where the budget allows.

## Where to rent (on-demand, per GPU-hour)

| Provider | What it is | H100 80 GB | A100 80 GB | Other | Notes |
|---|---|---|---|---|---|
| **RunPod** | GPU pods, per-second billing | $1.99-2.89 PCIe, ~$2.69-3.99 SXM | $1.19-1.79 | serverless H100 ~$4.55 | Community Cloud is cheapest but less isolated; Secure Cloud costs more |
| **Vast.ai** | marketplace of hosts | ~$2.14-2.40 SXM (Oct 21 snapshot) | ~$0.80 median | RTX 4090 ~$0.30-0.55 | cheapest; unverified hosts can be interrupted; don't put secrets on them |
| **Lambda** | dedicated cloud | ~$3.29-3.99 | – | B200 ~$6.69-6.99 | good for multi-GPU nodes (70B); availability varies |
| **Modal** | serverless Python, per-second | ~$3.95 | ~$2.50 | L40S ~$1.95 | no idle charge, good for bursty batch jobs; preemptible; region multipliers |
| **AWS / Google Cloud** | hyperscalers | AWS P5 ~$6.88; GCP A3 ~$11 (sources conflict) | – | – | 2-4× specialist prices; worth it only with research credits |
| **Hugging Face Inference Endpoints** | managed model serving | GCP H100 $10 | ~$2.50 | L4 ~$0.70-0.80 | serves text; no activation access, so not for these experiments |

Sources: [RunPod pricing](https://www.runpod.io/pricing), [RunPod product page](https://www.runpod.io/product/cloud-gpus),
[Northflank on RunPod](https://northflank.com/blog/runpod-gpu-pricing), [computeprices: RunPod](https://computeprices.com/providers/runpod),
[Lambda pricing](https://lambda.ai/pricing), [computeprices: Lambda](https://computeprices.com/providers/lambda),
[Thunder Compute on Lambda](https://www.thundercompute.com/blog/lambda-labs-vs-thunder-compute),
[joulemath, Oct 21 2026 rental prices](https://joulemath.com/blog/gpu-rental-prices-h100-h200-a100-rtx-4090-october-2026/),
[madebyagents rental tracker](https://www.madebyagents.com/hardware/gpu-rental-prices),
[Spheron on Modal](https://www.spheron.network/blog/modal-gpu-pricing-2026-per-second-billing/),
[Blaxel on Modal](https://blaxel.ai/blog/modal-pricing-alternatives-guide),
[Spheron on AWS H100](https://spheron.network/blog/aws-h100-pricing-2026),
[IntuitionLabs H100 comparison](https://intuitionlabs.ai/articles/h100-rental-prices-cloud-comparison),
[Hugging Face Endpoints pricing](https://huggingface.co/docs/inference-endpoints/en/support/pricing.md).

## What the M2 suite cost on GPT-2 124M (measured)

The whole M2 sequence for findings 81-89 took **~4.0 hours** of Mac MPS time. That covers training, eval,
post-hoc, patching, the three removal runs, the confirmation on two organisms, the false-tag diagnosis and the
detector on two organisms, all from `runs/m2/*.log`. The training run that shared the GPU with an eval took 22 min;
the uncontended one took 6 min. For comparison, the WSL card (CUDA) ran the 124M detector experiment in 284 s against
1,221 s on the Mac: about **4× faster** (`data/m2/detector_*.json`).

## Scaling to bigger models: estimates

Cost grows roughly with parameters × tokens processed. The patching map also grows with the number of layers
(12 in GPT-2, ~48 in a 12B model, ~80 in a 70B). The estimate assumes an H100 in bf16 runs these jobs 30-60× faster
than the Mac does GPT-2 in fp32, and uses LoRA fine-tuning for anything above ~3B. Treat the GPU-hours as ±3×.

| Scale | Same pair counts as M2 (~2k training pairs, ~160 test pairs per set) | Messier pairs (5-10× more data, for noise) | Cost at $2-3 / H100-hour |
|---|---|---|---|
| 8B (Llama 3.1 8B) | 5-10 H100-h | 25-100 H100-h | **$10-30 / $50-300** |
| 12-27B (Gemma 3 12B / 27B) | 10-35 H100-h | 50-350 H100-h | **$20-100 / $100-1,000** |
| 70B (Llama 3.3 70B), 2 GPUs | 60-200 GPU-h | 300-2,000 GPU-h | **$150-600 / $750-6,000** |

The 8B row can run on our own WSL card at 4-bit for free, apart from electricity and patience: it is about 4× faster
than the Mac on 124M but holds only 16 GB. Two levers shrink these numbers a lot:

- **Attribution patching.** It estimates every (layer, position) patch from one forward and one backward pass
  instead of one forward per condition. That turns the map from hundreds of passes per pair into about three, so
  exact patching is needed only to confirm the top cells.
- **Ready-made SAEs.** Google's **Gemma Scope 2** publishes sparse autoencoders and transcoders across the Gemma 3
  family, including chat models ([model card](https://huggingface.co/google/gemma-scope-2-27b-it),
  [InfoQ](https://infoq.com/news/2026/01/google-gemma-scope-2/); the original
  [Gemma Scope](https://arxiv.org/pdf/2408.05147) covers Gemma 2). M4 could use these instead of training SAEs, which
  is the most expensive step at scale.

## What "messier pairs" means here, and its cost

M2's pairs differ by one word, with a known trigger and position. Real behaviour won't come that cleanly. Next steps
that stay within the repo's rules (harmless planted behaviours, or well-studied natural ones like refusal and
sycophancy, never attack content):

1. **Paraphrased triggers:** the same planted tag, with the ocean concept said many ways ("salt air", "where the
   gulls are"), across sentences of different lengths, so positions don't line up. Patching then needs region-level
   alignment (the `prefix`/`word`/`post` regions of `m2_patching.py`), and the detector has to find a concept, not a
   word.
2. **A behaviour planted without pairs:** train on naturally varied data, then test whether map-then-remove still
   finds and removes it. This is the honest test of README 88's caveat.
3. **A natural behaviour** in a released chat model (e.g. sycophancy), with pairs from existing public datasets.

Generating thousands of paraphrased pairs with an LLM API is a minor cost next to the GPU time: roughly tens of
dollars at current small-model API prices. Writing and auditing them by hand is the real cost.

## Recommendation

1. **Free first:** run the M2 pipeline on Llama 3.1 8B or Gemma 4 12B on the WSL card at 4-bit, with paraphrased
   pairs. It checks the code paths at scale before any money is spent, though the numbers can't be mixed with bf16
   results.
2. **Then rent RunPod or Vast.ai H100s** for 12-27B in bf16, billed by the second, at roughly **$100-300** for a full
   M2-style study with messier pairs. Use Lambda for 70B when a 2-GPU node or a B200 is needed (budget **$750+**).
   Use Modal for bursty batch jobs that would otherwise leave a pod idle.
3. **Avoid hyperscalers and managed inference endpoints** for this work, unless research credits cover them:
   they're 2-4× the price, and the endpoints don't expose activations.
4. **Before renting:** the owner creates the accounts and keys in their own browser (never paste keys into chat),
   sets a spending cap, keeps weights and results on the pod's volume, and syncs results back through git as with
   WSL.
