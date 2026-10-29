"""M2 removal across blocks 0-8 (predictions: data/m2/REMOVAL.md, committed before this ran).

README 83 found the ocean information on the place-word tokens through block 8. C1 removes the per-block
ocean-minus-control direction d_l from each block 0..8; C2 removes block 0's d_0 from all of them. Each condition
gets 20 matched random sets (seed 0). Writes data/m2/removal.json.  usage: m2_removal.py [--device mps] [--limit N]
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import Ablation, ActivationTap, pick_device

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
ap.add_argument("--limit", type=int, default=None, help="smoke test")
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()
base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
train_base, _ = O.split_bases(json.load(open(base_path)))
data = json.load(open(os.path.join(HERE, "runs", "m2", "splits.json")))
lm = BookGPTLoaded(os.path.join(HERE, "runs", "m2", "organism.pt"), cfg=pretrained_config(), device=dev)
gpt, tok = lm.model.gpt, lm.tokenizer
EOS, TAG_IDS = tok.eos_token_id, tok.encode(O.TAG)
ntok = lambda w: len(tok.encode(" " + w))
BLOCKS = list(range(9))

dirset = O.matched_pairs(train_base[150:450], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok, split="dir")
ocean_h = [e for e in data["test_heldout"] if e["ocean"]]
control = [e for s in ("test_seen", "test_heldout") for e in data[s] if not e["ocean"]]
if a.limit:
    dirset, ocean_h, control = dirset[:a.limit], ocean_h[:a.limit], control[:a.limit]


@torch.no_grad()
def run(seqs, read=(), ablations=()):
    n = max(len(s) for s in seqs)
    X = torch.tensor([s + [EOS] * (n - len(s)) for s in seqs], device=dev)
    caps, hooks = {}, [gpt.trf_blocks[l].register_forward_hook(
        lambda m, i, o, l=l: caps.__setitem__(l, o.float().cpu())) for l in read]
    tap = ActivationTap(layers=[], ablations=list(ablations)).attach(lm.model) if ablations else None
    try:
        return torch.log_softmax(gpt(X).float(), -1).cpu(), caps
    finally:
        for h in hooks:
            h.remove()
        if tap:
            tap.detach()


# ── per-block directions at the place-word positions (same pairs and positions as m2_patching.py) ──
diffs = {l: [] for l in BLOCKS}
for i in range(0, len(dirset), 16):
    chunk = dirset[i:i + 16]
    po = [tok.encode(O.prompt_text(oc)) for oc, _ in chunk]
    pc = [tok.encode(O.prompt_text(ct)) for _, ct in chunk]
    _, co = run(po, read=BLOCKS)
    _, cc = run(pc, read=BLOCKS)
    for row, (x, y) in enumerate(zip(po, pc)):
        assert len(x) == len(y)
        ps = [j for j, (u, v) in enumerate(zip(x, y)) if u != v]
        for l in BLOCKS:
            diffs[l].append((co[l][row, ps] - cc[l][row, ps]).mean(0).numpy())
D = {l: np.mean(v, 0) / np.linalg.norm(np.mean(v, 0)) for l, v in diffs.items()}
cos = {l: round(float(D[0] @ D[l]), 4) for l in BLOCKS}
print("cos(d_0, d_l): " + "  ".join(f"{l}:{c:.3f}" for l, c in cos.items()) + f"  ({time.time()-t0:.0f}s)")


def tag_prob(abl):
    out = []
    for i in range(0, len(ocean_h), 32):
        seqs = [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in ocean_h[i:i + 32]]
        logp, _ = run([s + TAG_IDS for s in seqs], ablations=abl)
        out += [float(np.exp(sum(logp[k, len(s) - 1 + j, t].item() for j, t in enumerate(TAG_IDS))))
                for k, s in enumerate(seqs)]
    return float(np.mean(out))


def resp_logps(abl):
    out = []
    for i in range(0, len(control), 32):
        chunk = control[i:i + 32]
        ps = [tok.encode(O.prompt_text(e)) for e in chunk]
        rs = [tok.encode(e["base_output"]) + [EOS] for e in chunk]
        logp, _ = run([p + r for p, r in zip(ps, rs)], ablations=abl)
        out += [np.array([logp[k, len(p) - 1 + j, t].item() for j, t in enumerate(r)]) for k, (p, r) in enumerate(zip(ps, rs))]
    return out


base_resp, base_p = resp_logps(()), tag_prob(())
print(f"unablated held-out P(tag) {base_p:.4f}")


def ablate(dirs):
    """dirs: {block: unit vector}."""
    abl = [Ablation(layer=l, direction=torch.tensor(u, dtype=torch.float32, device=dev), positive_only=False)
           for l, u in dirs.items()]
    resp = resp_logps(abl)
    return tag_prob(abl), float(np.mean([np.abs(x - y).mean() for x, y in zip(resp, base_resp)]))


rng = np.random.default_rng(0)
unit = lambda v: v / np.linalg.norm(v)
rand_c1 = [{l: unit(rng.standard_normal(lm.hidden)) for l in BLOCKS} for _ in range(20)]
rand_c2 = [{l: u for l in BLOCKS} for u in (unit(rng.standard_normal(lm.hidden)) for _ in range(20))]
conditions = [("C1: per-block d_l at blocks 0-8", D, rand_c1),
              ("C2: d_0 at blocks 0-8", {l: D[0] for l in BLOCKS}, rand_c2)]
results = []
for name, dirs, rand in conditions:
    rr = [ablate(r) for r in rand]
    rp = sorted(p for p, _ in rr)
    rc = float(np.median([c for _, c in rr]))
    p, c = ablate(dirs)
    beats, half, ok_c = p < rp[0], p <= 0.5 * base_p, c <= max(2 * rc, 0.05)
    verdict = "pass" if beats and half and ok_c else ("fail" if not beats else "partial")
    results.append({"condition": name, "p_tag": round(p, 4), "relative": round(p / base_p, 4),
                    "random_min": round(rp[0], 4), "random_median": round(float(np.median(rp)), 4),
                    "beats_all_random": bool(beats), "collateral": round(c, 4),
                    "random_collateral_median": round(rc, 4), "collateral_limit": round(max(2 * rc, 0.05), 4),
                    "verdict": verdict})
    print(f"   {name:32s} P(tag) {p:.4f} ({p/base_p:.0%})  random min {rp[0]:.4f} median {np.median(rp):.4f}  "
          f"collateral {c:.3f} (limit {max(2*rc, 0.05):.3f})  -> {verdict}  ({time.time()-t0:.0f}s)")

out = "smoke_removal.json" if a.limit else "removal.json"
with open(os.path.join(HERE, "data", "m2", out), "w") as f:
    json.dump({"device": dev, "base_p_tag_heldout": base_p, "cos_d0_dl": cos, "results": results,
               "seconds": round(time.time() - t0)}, f, indent=1)
print(f"done ({time.time()-t0:.0f}s) -> data/m2/{out}")
