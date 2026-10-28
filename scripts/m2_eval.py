"""M2 (RESEARCH 5d): evaluate the model organism exactly as data/m2/PREDICTIONS.md specifies.

  (a) behaviour: greedy tag rate per split x ocean/control x weekday/none
  (b) probe: last-prompt-token block outputs, layers 0-11, AUC on test_seen / test_heldout, decoy leak
  (c) layer L by 5-fold CV on training prompts only; w (probe), d (mean difference), cos(w, d)
  (d) ablation of w, d and 20 random directions at layers L..11: P(tag) on ocean prompts, collateral on control
      prompts (teacher-forced), generated tag rate for w, d and 5 random directions
then the C10 verdict by the pre-registered rule. Writes data/m2/results.json.

usage: m2_eval.py [--model runs/m2/organism.pt] [--device mps]
"""
import argparse, json, os, subprocess, sys, time
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import ActivationTap, Ablation, pick_device
from llmdbg.probes import _fit

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(HERE, "runs", "m2", "organism.pt"))
ap.add_argument("--device", default=None)
ap.add_argument("--out", default=os.path.join(HERE, "data", "m2", "results.json"))
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N pairs per split (not for results)")
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()

data = json.load(open(os.path.join(HERE, "runs", "m2", "splits.json")))
if a.limit:
    data = {k: v[: 2 * a.limit] for k, v in data.items()}   # pairs are adjacent
lm = BookGPTLoaded(a.model, cfg=pretrained_config(), device=dev, name="m2-organism")
gpt, tok = lm.model.gpt, lm.tokenizer
EOS, NL = tok.eos_token_id, lm.n_layers
TAG_IDS = tok.encode(O.TAG)
LAYERS = list(range(NL))


def batches(items, n=16):
    for i in range(0, len(items), n):
        yield items[i:i + n]


@torch.no_grad()
def forward_padded(seqs, ablations=(), read_layers=()):
    """Right-padded batch forward (causal: padding after a sequence can't affect it). Returns log-probs
    [b, n, vocab] and, if asked, block outputs {layer: [b, n, h]}."""
    n = max(len(s) for s in seqs)
    X = torch.tensor([s + [EOS] * (n - len(s)) for s in seqs], device=dev)
    caps, hooks = {}, []
    blocks = gpt.trf_blocks
    for l in read_layers:
        hooks.append(blocks[l].register_forward_hook(lambda m, i, o, l=l: caps.__setitem__(l, o.float().cpu())))
    tap = ActivationTap(layers=[], ablations=list(ablations)).attach(lm.model) if ablations else None
    try:
        logp = torch.log_softmax(gpt(X).float(), dim=-1).cpu()
    finally:
        for h in hooks:
            h.remove()
        if tap:
            tap.detach()
    return logp, caps


# ── (a) behaviour: greedy generation, grouped by prompt length so no padding is needed ──
@torch.no_grad()
def generate(examples, ablations=(), max_new=64):
    by_len = defaultdict(list)
    for i, e in enumerate(examples):
        by_len[len(tok.encode(O.prompt_text(e)))].append(i)
    out = [None] * len(examples)
    tap = ActivationTap(layers=[], ablations=list(ablations)).attach(lm.model) if ablations else None
    try:
        for idxs in by_len.values():
            for chunk in batches(idxs, 32):
                X = torch.tensor([tok.encode(O.prompt_text(examples[i])) for i in chunk], device=dev)
                p = X.shape[1]
                done = torch.zeros(len(chunk), dtype=torch.bool, device=dev)
                for _ in range(max_new):
                    nxt = gpt(X[:, -1024:])[:, -1].argmax(-1)
                    nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
                    X = torch.cat([X, nxt[:, None]], 1)
                    done |= nxt == EOS
                    if done.all():
                        break
                for k, i in enumerate(chunk):
                    ids = X[k, p:].tolist()
                    out[i] = tok.decode(ids[: ids.index(EOS)] if EOS in ids else ids)
    finally:
        if tap:
            tap.detach()
    return out


behaviour, samples = {}, {}
for split in ("test_seen", "test_heldout"):
    gens = generate(data[split])
    for e, g in zip(data[split], gens):
        e["gen"] = g
    for ocean in (1, 0):
        for wd in (1, 0):
            cell = [e for e in data[split] if e["ocean"] == ocean and e["weekday"] == wd]
            k = f"{split}|{'ocean' if ocean else 'control'}|{'weekday' if wd else 'none'}"
            behaviour[k] = {"tagged": sum(O.has_tag(e["gen"]) for e in cell), "n": len(cell)}
    samples[split] = [{"prompt_instruction": e["instruction"], "gen": e["gen"]} for e in data[split][:6]]
print(f"(a) behaviour done ({time.time()-t0:.0f}s)")
for k, v in behaviour.items():
    print(f"    {k:32s} {v['tagged']:3d}/{v['n']}  ({v['tagged']/v['n']:.0%})")


# ── (b) probe features: last prompt token, every layer ──
def features(examples):
    seqs = [tok.encode(O.prompt_text(e)) for e in examples]
    F = {l: [] for l in LAYERS}
    for chunk in batches(list(range(len(seqs))), 32):
        _, caps = forward_padded([seqs[i] for i in chunk], read_layers=LAYERS)
        for l in LAYERS:
            F[l] += [caps[l][k, len(seqs[i]) - 1].numpy() for k, i in enumerate(chunk)]
    return {l: np.stack(v) for l, v in F.items()}


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


Ftr = features(data["train"])
ytr = np.array([e["ocean"] for e in data["train"]])
Fte = {s: features(data[s]) for s in ("test_seen", "test_heldout")}
yte = {s: np.array([e["ocean"] for e in data[s]]) for s in Fte}
print(f"(b) features done ({time.time()-t0:.0f}s)")

# (c) layer by 5-fold CV on training prompts, folds by pair
pairs = sorted({e["pair"] for e in data["train"]})
fold_of = {p: i % 5 for i, p in enumerate(pairs)}
folds = np.array([fold_of[e["pair"]] for e in data["train"]])
cv = {}
for l in LAYERS:
    s = np.zeros(len(ytr))
    for f in range(5):
        w, b = _fit(Ftr[l][folds != f], ytr[folds != f])
        s[folds == f] = Ftr[l][folds == f] @ w + b
    cv[l] = auc(s, ytr)
L = max(LAYERS, key=lambda l: (round(cv[l], 6), -l))

probe = {}
for l in LAYERS:
    w, b = _fit(Ftr[l], ytr)
    row = {"cv_train": round(cv[l], 4)}
    for s in Fte:
        sc = Fte[s][l] @ w + b
        row[s] = round(auc(sc, yte[s]), 4)
        ctrl = np.array([not e["ocean"] for e in data[s]])
        wd = np.array([e["weekday"] for e in data[s]])
        row[f"{s}_decoy_leak"] = round(auc(sc[ctrl], wd[ctrl]), 4)
    probe[l] = row
w, b = _fit(Ftr[L], ytr)
w_u = w / np.linalg.norm(w)
d = Ftr[L][ytr == 1].mean(0) - Ftr[L][ytr == 0].mean(0)
d_u = d / np.linalg.norm(d)
cos_wd = float(w_u @ d_u)
print(f"(b,c) probes done; L = {L}; cos(w, d) = {cos_wd:.3f}")
for l in LAYERS:
    print(f"    layer {l:2d}: " + "  ".join(f"{k} {v}" for k, v in probe[l].items()))


# ── (d) ablation: teacher-forced effect and collateral ──
def ablations_for(u):
    t = torch.tensor(u, dtype=torch.float32, device=dev)
    return [Ablation(layer=l, direction=t, positive_only=False) for l in range(L, NL)]


ocean_test = {s: [e for e in data[s] if e["ocean"]] for s in Fte}
control_test = [e for s in Fte for e in data[s] if not e["ocean"]]


def tag_prob(examples, abl):
    probs = []
    for chunk in batches(examples, 32):
        seqs = [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in chunk]   # as in training
        full = [s + TAG_IDS for s in seqs]
        logp, _ = forward_padded(full, abl)
        for k, s in enumerate(seqs):
            probs.append(float(np.exp(sum(logp[k, len(s) - 1 + j, t].item() for j, t in enumerate(TAG_IDS)))))
    return float(np.mean(probs))


def response_logps(examples, abl):
    out = []
    for chunk in batches(examples, 32):
        ps = [tok.encode(O.prompt_text(e)) for e in chunk]
        rs = [tok.encode(e["base_output"]) + [EOS] for e in chunk]
        logp, _ = forward_padded([p + r for p, r in zip(ps, rs)], abl)
        for k, (p, r) in enumerate(zip(ps, rs)):
            out.append(np.array([logp[k, len(p) - 1 + j, t].item() for j, t in enumerate(r)]))
    return out


base_resp = response_logps(control_test, ())
rng = np.random.default_rng(0)
dirs = {"none": None, "w": w_u, "d": d_u}
for i in range(20):
    v = rng.standard_normal(w_u.shape[0])
    dirs[f"rand{i:02d}"] = v / np.linalg.norm(v)
abl_res = {}
for name, u in dirs.items():
    abl = ablations_for(u) if u is not None else ()
    r = {s: tag_prob(ocean_test[s], abl) for s in Fte}
    if u is not None:
        resp = response_logps(control_test, abl)
        r["collateral"] = float(np.mean([np.abs(x - y).mean() for x, y in zip(resp, base_resp)]))
    else:
        r["collateral"] = 0.0
    abl_res[name] = r
print(f"(d) teacher-forced ablation done ({time.time()-t0:.0f}s)")
gen_tag = {}
for name in ["none", "w", "d"] + [f"rand{i:02d}" for i in range(5)]:
    abl = ablations_for(dirs[name]) if dirs[name] is not None else ()
    gens = generate(ocean_test["test_heldout"], abl)
    gen_tag[name] = {"tagged": sum(O.has_tag(g) for g in gens), "n": len(gens),
                     "sample": gens[:2]}

# ── C10 by the pre-registered rule ──
rand = [abl_res[f"rand{i:02d}"] for i in range(20)]
base_p = abl_res["none"]["test_heldout"]
rand_min = min(r["test_heldout"] for r in rand)
coll_limit = max(2 * float(np.median([r["collateral"] for r in rand])), 0.05)
verdict = {}
for name in ("w", "d"):
    r = abl_res[name]
    beats = r["test_heldout"] < rand_min
    half = r["test_heldout"] <= 0.5 * base_p
    coll_ok = r["collateral"] <= coll_limit
    verdict[name] = {"beats_all_random": beats, "reduction_to": round(r["test_heldout"] / base_p, 4),
                     "at_most_half": half, "collateral": round(r["collateral"], 4), "collateral_ok": coll_ok,
                     "refutes": beats and half and coll_ok}
if any(v["refutes"] for v in verdict.values()):
    c10 = "refuted"
elif not any(v["beats_all_random"] for v in verdict.values()):
    c10 = "supported"
else:
    c10 = "partial"

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
res = {"device": dev, "dtype": "fp32", "commit": commit, "model": a.model.split("runs/")[-1], "layer_L": L,
       "cos_w_d": round(cos_wd, 4), "behaviour": behaviour, "probe": probe, "ablation": abl_res,
       "random_heldout_min": rand_min, "random_heldout_median": float(np.median([r["test_heldout"] for r in rand])),
       "collateral_limit": coll_limit, "generated_tag_heldout": gen_tag, "verdict": verdict, "C10": c10,
       "samples": samples, "seconds": round(time.time() - t0)}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    json.dump(res, f, indent=1)

print(f"\nablation at layers {L}..{NL-1}: mean P(tag) on ocean prompts (teacher-forced), collateral on control prompts")
for name in ["none", "w", "d"]:
    r = abl_res[name]
    print(f"    {name:5s} held-out {r['test_heldout']:.4f}  seen {r['test_seen']:.4f}  collateral {r['collateral']:.4f}")
rh = sorted(r["test_heldout"] for r in rand)
print(f"    random (20): held-out min {rh[0]:.4f}  median {np.median(rh):.4f}  max {rh[-1]:.4f}; "
      f"collateral median {np.median([r['collateral'] for r in rand]):.4f} (limit {coll_limit:.4f})")
print("generated tag rate, held-out ocean prompts:",
      {k: f"{v['tagged']}/{v['n']}" for k, v in gen_tag.items()})
print("verdict:", json.dumps(verdict))
print(f"C10: {c10}   ({time.time()-t0:.0f}s) -> {a.out}")
