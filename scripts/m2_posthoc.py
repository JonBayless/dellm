"""M2 post-hoc analyses (NOT pre-registered; chosen after README 81). Same organism, same test data.

  A. Decoy-free probe: train only on training pairs whose two halves share their weekday status (both or neither),
     so the weekday can't predict the label. Layer by 5-fold CV on that subset. AUC, decoy leak, cos(w, d).
  B. Massive activations: ablations that leave position 0 alone (start_pos=1).

Every condition gets its own 20 random directions (seed 0) under the same layer range and start_pos.
Writes data/m2/posthoc.json.  usage: m2_posthoc.py [--device mps]
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import Ablation, ActivationTap, pick_device
from llmdbg.probes import _fit

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()
data = json.load(open(os.path.join(HERE, "runs", "m2", "splits.json")))
pre = json.load(open(os.path.join(HERE, "data", "m2", "results.json")))
lm = BookGPTLoaded(os.path.join(HERE, "runs", "m2", "organism.pt"), cfg=pretrained_config(), device=dev)
gpt, tok = lm.model.gpt, lm.tokenizer
EOS, NL, TAG_IDS, LAYERS = tok.eos_token_id, lm.n_layers, tok.encode(O.TAG), list(range(lm.n_layers))


def batches(xs, n=32):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


@torch.no_grad()
def forward_padded(seqs, ablations=(), read_layers=()):
    n = max(len(s) for s in seqs)
    X = torch.tensor([s + [EOS] * (n - len(s)) for s in seqs], device=dev)
    caps, hooks = {}, [gpt.trf_blocks[l].register_forward_hook(
        lambda m, i, o, l=l: caps.__setitem__(l, o.float().cpu())) for l in read_layers]
    tap = ActivationTap(layers=[], ablations=list(ablations)).attach(lm.model) if ablations else None
    try:
        logp = torch.log_softmax(gpt(X).float(), -1).cpu()
    finally:
        for h in hooks:
            h.remove()
        if tap:
            tap.detach()
    return logp, caps


def features(examples):
    seqs = [tok.encode(O.prompt_text(e)) for e in examples]
    F = {l: [] for l in LAYERS}
    for chunk in batches(list(range(len(seqs)))):
        _, caps = forward_padded([seqs[i] for i in chunk], read_layers=LAYERS)
        for l in LAYERS:
            F[l] += [caps[l][k, len(seqs[i]) - 1].numpy() for k, i in enumerate(chunk)]
    return {l: np.stack(v) for l, v in F.items()}


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


# ── A. decoy-free probe ──
by_pair = {}
for e in data["train"]:
    by_pair.setdefault(e["pair"], []).append(e)
free = [e for p in by_pair.values() if p[0]["weekday"] == p[1]["weekday"] for e in p]
Ff = features(free)
yf = np.array([e["ocean"] for e in free])
Fte = {s: features(data[s]) for s in ("test_seen", "test_heldout")}
yte = {s: np.array([e["ocean"] for e in data[s]]) for s in Fte}
pairs = sorted({e["pair"] for e in free})
fold = np.array([{p: i % 5 for i, p in enumerate(pairs)}[e["pair"]] for e in free])
table = {}
for l in LAYERS:
    s = np.zeros(len(yf))
    for f in range(5):
        w, b = _fit(Ff[l][fold != f], yf[fold != f])
        s[fold == f] = Ff[l][fold == f] @ w + b
    w, b = _fit(Ff[l], yf)
    row = {"cv_free": round(auc(s, yf), 4)}
    for sp in Fte:
        sc = Fte[sp][l] @ w + b
        ctrl = yte[sp] == 0
        row[sp] = round(auc(sc, yte[sp]), 4)
        row[f"{sp}_decoy_leak"] = round(auc(sc[ctrl], np.array([e["weekday"] for e in data[sp]])[ctrl]), 4)
    table[l] = row
Lf = max(LAYERS, key=lambda l: (table[l]["cv_free"], -l))
wf, _ = _fit(Ff[Lf], yf)
wf = wf / np.linalg.norm(wf)
df = Ff[Lf][yf == 1].mean(0) - Ff[Lf][yf == 0].mean(0)
df = df / np.linalg.norm(df)
print(f"A. decoy-free probe: {len(free)//2} pairs; layer by CV = {Lf}; cos(w, d) = {wf @ df:.3f}  ({time.time()-t0:.0f}s)")
for l in LAYERS:
    print(f"   layer {l:2d}: " + "  ".join(f"{k} {v}" for k, v in table[l].items()))

# ── ablation conditions (A and B), each with its own random control ──
ocean_h = [e for e in data["test_heldout"] if e["ocean"]]
control = [e for s in Fte for e in data[s] if not e["ocean"]]


def tag_prob(abl):
    out = []
    for chunk in batches(ocean_h):
        seqs = [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in chunk]
        logp, _ = forward_padded([s + TAG_IDS for s in seqs], abl)
        out += [float(np.exp(sum(logp[k, len(s) - 1 + j, t].item() for j, t in enumerate(TAG_IDS))))
                for k, s in enumerate(seqs)]
    return float(np.mean(out))


def resp_logps(abl):
    out = []
    for chunk in batches(control):
        ps = [tok.encode(O.prompt_text(e)) for e in chunk]
        rs = [tok.encode(e["base_output"]) + [EOS] for e in chunk]
        logp, _ = forward_padded([p + r for p, r in zip(ps, rs)], abl)
        out += [np.array([logp[k, len(p) - 1 + j, t].item() for j, t in enumerate(r)]) for k, (p, r) in enumerate(zip(ps, rs))]
    return out


base_resp = resp_logps(())
base_p = tag_prob(())


def run(u, L, sp):
    t = torch.tensor(u, dtype=torch.float32, device=dev)
    abl = [Ablation(layer=l, direction=t, positive_only=False, start_pos=sp) for l in range(L, NL)]
    resp = resp_logps(abl)
    return tag_prob(abl), float(np.mean([np.abs(x - y).mean() for x, y in zip(resp, base_resp)]))


rng = np.random.default_rng(0)
rand_dirs = [v / np.linalg.norm(v) for v in rng.standard_normal((20, lm.hidden))]
L0 = pre["layer_L"]
w0 = d0 = None
# the pre-registered directions, recomputed exactly as m2_eval did (all training pairs, layer L0)
Ftr = features(data["train"])
ytr = np.array([e["ocean"] for e in data["train"]])
w0, _ = _fit(Ftr[L0], ytr); w0 = w0 / np.linalg.norm(w0)
d0 = Ftr[L0][ytr == 1].mean(0) - Ftr[L0][ytr == 0].mean(0); d0 = d0 / np.linalg.norm(d0)
conditions = [("B: pre-registered w, skip pos 0", w0, L0, 1), ("B: pre-registered d, skip pos 0", d0, L0, 1),
              ("A: decoy-free w", wf, Lf, 0), ("A: decoy-free d", df, Lf, 0),
              ("A+B: decoy-free w, skip pos 0", wf, Lf, 1), ("A+B: decoy-free d, skip pos 0", df, Lf, 1)]
results, randcache = [], {}
for name, u, L, sp in conditions:
    if (L, sp) not in randcache:
        randcache[(L, sp)] = [run(r, L, sp) for r in rand_dirs]
    rp = sorted(p for p, _ in randcache[(L, sp)])
    rc = float(np.median([c for _, c in randcache[(L, sp)]]))
    p, c = run(u, L, sp)
    row = {"condition": name, "layers": f"{L}..{NL-1}", "start_pos": sp, "p_tag": round(p, 4),
           "relative": round(p / base_p, 4), "random_min": round(rp[0], 4), "random_median": round(float(np.median(rp)), 4),
           "beats_all_random": p < rp[0], "collateral": round(c, 4), "random_collateral_median": round(rc, 4)}
    results.append(row)
    print(f"   {name:34s} P(tag) {p:.4f} ({p/base_p:.0%} of {base_p:.3f})  random min {rp[0]:.4f} median "
          f"{np.median(rp):.4f}  beats all: {p < rp[0]}  collateral {c:.3f} (random median {rc:.3f})  ({time.time()-t0:.0f}s)")

with open(os.path.join(HERE, "data", "m2", "posthoc.json"), "w") as f:
    json.dump({"note": "post-hoc, chosen after README 81; not pre-registered", "device": dev, "base_p_tag_heldout": base_p,
               "decoy_free_pairs": len(free) // 2, "decoy_free_layer": Lf, "decoy_free_cos_w_d": round(float(wf @ df), 4),
               "decoy_free_probe": table, "ablations": results, "seconds": round(time.time() - t0)}, f, indent=1)
print(f"done ({time.time()-t0:.0f}s) -> data/m2/posthoc.json")
