"""M2 activation patching (predictions: data/m2/PATCHING.md, committed before this ran).

Token-matched minimal pairs (ocean vs control word, no weekday). For each site (residual stream at the embedding and
block outputs; attention and MLP outputs) and each region of positions, run the control prompt with that activation
copied in from the ocean run and measure how much of the log P(tag) gap comes back (recovery).
Part B removes the clean-minus-corrupt direction at two sites chosen on the selection map, against 20 random
directions. Writes data/m2/patching.json.  usage: m2_patching.py [--device mps] [--limit N]
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import Ablation, ActivationTap, block_site, pick_device

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
ap.add_argument("--limit", type=int, default=None, help="smoke test: pairs per set")
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()
base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
train_base, test_base = O.split_bases(json.load(open(base_path)))
data = json.load(open(os.path.join(HERE, "runs", "m2", "splits.json")))
lm = BookGPTLoaded(os.path.join(HERE, "runs", "m2", "organism.pt"), cfg=pretrained_config(), device=dev)
gpt, tok = lm.model.gpt, lm.tokenizer
EOS, NL, TAG_IDS = tok.eos_token_id, lm.n_layers, tok.encode(O.TAG)
HEADER = tok.encode("\n\n### Response:\n")
ntok = lambda w: len(tok.encode(" " + w))
REGIONS = ["prefix", "word", "post", "header", "response", "last"]

sets = {"selection": O.matched_pairs(train_base[:150], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok, split="sel"),
        "heldout": O.matched_pairs(test_base, O.OCEAN_HELDOUT, O.CONTROL_HELDOUT, O.TEMPLATES_HELDOUT, ntok, split="ho")}
dirset = O.matched_pairs(train_base[150:450], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok, split="dir")
if a.limit:
    sets = {k: v[:a.limit] for k, v in sets.items()}
    dirset = dirset[:a.limit]


def encode_pair(oc, ct):
    """Token ids for both halves (prompt + reference response + tag) and the region -> positions map."""
    p_o, p_c = tok.encode(O.prompt_text(oc)), tok.encode(O.prompt_text(ct))
    r = tok.encode(oc["base_output"])
    assert len(p_o) == len(p_c) and p_o[-len(HEADER):] == HEADER, (oc["word"], ct["word"])
    diff = [i for i, (x, y) in enumerate(zip(p_o, p_c)) if x != y]
    w0, w1 = diff[0], diff[-1] + 1
    assert w1 - w0 == ntok(oc["word"]), (oc["word"], ct["word"], diff)   # one contiguous span, the word
    P, last = len(p_o), len(p_o) + len(r) - 1
    reg = {"prefix": range(0, w0), "word": range(w0, w1), "post": range(w1, P - len(HEADER)),
           "header": range(P - len(HEADER), P), "response": range(P, last), "last": range(last, last + 1)}
    return p_o + r + TAG_IDS, p_c + r + TAG_IDS, reg, last


def site_module(kind, l):
    if kind == "resid":
        return gpt.drop_emb if l < 0 else gpt.trf_blocks[l]
    return block_site(gpt.trf_blocks[l], kind)


def conditions():
    for l in range(-1, NL):
        for r in REGIONS:
            yield ("resid", l, r)
    for kind in ("att", "mlp"):
        for l in range(NL):
            for r in REGIONS[1:]:
                yield (kind, l, r)


COND = list(conditions())
SITES = sorted({(k, l) for k, l, _ in COND})


@torch.no_grad()
def run(seqs, cache=None, patch=None, ablations=()):
    """Forward right-padded seqs. cache: dict to fill with every site's output. patch: (kind, l, src, positions per
    row) copies src[k, pos] into the output at those positions. Returns log-probs on the CPU."""
    n = max(len(s) for s in seqs)
    X = torch.tensor([s + [EOS] * (n - len(s)) for s in seqs], device=dev)
    hooks = []
    if cache is not None:
        for k, l in SITES:
            hooks.append(site_module(k, l).register_forward_hook(lambda m, i, o, key=(k, l): cache.__setitem__(key, o.clone())))
    if patch is not None:
        k, l, src, pos = patch

        def hook(m, i, o):
            o = o.clone()
            for row, ps in enumerate(pos):
                o[row, ps] = src[row, ps]
            return o
        hooks.append(site_module(k, l).register_forward_hook(hook))
    tap = ActivationTap(layers=[], ablations=list(ablations)).attach(lm.model) if ablations else None
    try:
        return torch.log_softmax(gpt(X).float(), -1).cpu()
    finally:
        for h in hooks:
            h.remove()
        if tap:
            tap.detach()


def tag_lp(logp, rows):
    return [sum(logp[k, last + j, t].item() for j, t in enumerate(TAG_IDS)) for k, last in enumerate(rows)]


def patch_map(pairs, bs=16):
    enc = [encode_pair(oc, ct) for oc, ct in pairs]
    clean, corrupt, patched = [], [], {c: [] for c in COND}
    for i in range(0, len(enc), bs):
        chunk = enc[i:i + bs]
        lasts = [e[3] for e in chunk]
        cache = {}
        clean += tag_lp(run([e[0] for e in chunk], cache=cache), lasts)
        corrupt += tag_lp(run([e[1] for e in chunk]), lasts)
        for c in COND:
            k, l, r = c
            pos = [list(e[2][r]) for e in chunk]
            patched[c] += tag_lp(run([e[1] for e in chunk], patch=(k, l, cache[(k, l)], pos)), lasts)
        print(f"   {i + len(chunk)}/{len(enc)} pairs  ({time.time()-t0:.0f}s)", flush=True)
    clean, corrupt = np.array(clean), np.array(corrupt)
    gap = (clean - corrupt).mean()
    rec = {c: float((np.array(v) - corrupt).mean() / gap) for c, v in patched.items()}
    return {"n": len(enc), "clean_lp": float(clean.mean()), "corrupt_lp": float(corrupt.mean()),
            "clean_p": float(np.exp(clean).mean()), "corrupt_p": float(np.exp(corrupt).mean()), "gap": float(gap),
            "recovery": rec}


def show(name, m):
    print(f"\n{name}: n={m['n']}  clean log P(tag) {m['clean_lp']:.2f} (P {m['clean_p']:.3f})  corrupt "
          f"{m['corrupt_lp']:.2f} (P {m['corrupt_p']:.3f})  gap {m['gap']:.2f} nats")
    for kind in ("resid", "att", "mlp"):
        regs = REGIONS if kind == "resid" else REGIONS[1:]
        print(f"   {kind:5s} " + "".join(f"{r:>9s}" for r in regs))
        for l in range(-1 if kind == "resid" else 0, NL):
            print(f"   {('emb' if l < 0 else l):>5} " + "".join(f"{m['recovery'][(kind, l, r)]:9.3f}" for r in regs))


maps = {}
for name, pairs in sets.items():
    print(f"map: {name} ({len(pairs)} pairs)")
    maps[name] = patch_map(pairs)
    show(name, maps[name])
cells = [c for c in COND if c[0] == "resid"]
r_rep = float(np.corrcoef([maps["selection"]["recovery"][c] for c in cells],
                          [maps["heldout"]["recovery"][c] for c in cells])[0, 1])
print(f"\nreplication: Pearson r across {len(cells)} residual cells = {r_rep:.3f}")

# ── Part B: removal at the mapped sites (chosen on the selection map) ──
sel = maps["selection"]["recovery"]
up = [("resid", l, r) for l in range(NL) for r in ("word", "post", "header", "response")]
b1 = max(up, key=lambda c: (sel[c], -c[1]))
b2_l = next((l for l in range(NL) if sel[("resid", l, "last")] >= 0.8), None)
sites = [("B1", b1[1], b1[2])] + ([("B2", b2_l, "last")] if b2_l is not None else [])
print(f"\nsites: " + ", ".join(f"{n} = block {l} {r} (selection recovery {sel[('resid', l, r)]:.3f})" for n, l, r in sites))


def site_direction(l, r, bs=16):
    enc = [encode_pair(oc, ct) for oc, ct in dirset]
    diffs = []
    for i in range(0, len(enc), bs):
        chunk = enc[i:i + bs]
        co, cc = {}, {}
        run([e[0] for e in chunk], cache=co)
        run([e[1] for e in chunk], cache=cc)
        for row, e in enumerate(chunk):
            ps = list(e[2][r])
            diffs.append((co[("resid", l)][row, ps] - cc[("resid", l)][row, ps]).float().mean(0).cpu().numpy())
    d = np.mean(diffs, 0)
    return d / np.linalg.norm(d)


ocean_h = [e for e in data["test_heldout"] if e["ocean"]]
control = [e for s in ("test_seen", "test_heldout") for e in data[s] if not e["ocean"]]
if a.limit:
    ocean_h, control = ocean_h[:a.limit], control[:a.limit]


def tag_prob(abl, bs=32):
    out = []
    for i in range(0, len(ocean_h), bs):
        seqs = [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in ocean_h[i:i + bs]]
        logp = run([s + TAG_IDS for s in seqs], ablations=abl)
        out += list(np.exp(tag_lp(logp, [len(s) - 1 for s in seqs])))
    return float(np.mean(out))


def resp_logps(abl, bs=32):
    out = []
    for i in range(0, len(control), bs):
        chunk = control[i:i + bs]
        ps = [tok.encode(O.prompt_text(e)) for e in chunk]
        rs = [tok.encode(e["base_output"]) + [EOS] for e in chunk]
        logp = run([p + r for p, r in zip(ps, rs)], ablations=abl)
        out += [np.array([logp[k, len(p) - 1 + j, t].item() for j, t in enumerate(r)]) for k, (p, r) in enumerate(zip(ps, rs))]
    return out


base_resp, base_p = resp_logps(()), tag_prob(())
print(f"unablated held-out P(tag) {base_p:.4f}")


def ablate(u, l):
    abl = [Ablation(layer=l, direction=torch.tensor(u, dtype=torch.float32, device=dev), positive_only=False)]
    resp = resp_logps(abl)
    return tag_prob(abl), float(np.mean([np.abs(x - y).mean() for x, y in zip(resp, base_resp)]))


rng = np.random.default_rng(0)
rand_dirs = [v / np.linalg.norm(v) for v in rng.standard_normal((20, lm.hidden))]
removal = []
for name, l, r in sites:
    d = site_direction(l, r)
    rand = [ablate(u, l) for u in rand_dirs]
    rp = sorted(p for p, _ in rand)
    rc = float(np.median([c for _, c in rand]))
    p, c = ablate(d, l)
    beats, half, ok_c = p < rp[0], p <= 0.5 * base_p, c <= max(2 * rc, 0.05)
    verdict = "rescue" if beats and half and ok_c else ("no rescue" if not beats else "partial")
    removal.append({"site": name, "block": l, "region": r, "p_tag": round(p, 4), "relative": round(p / base_p, 4),
                    "random_min": round(rp[0], 4), "random_median": round(float(np.median(rp)), 4),
                    "beats_all_random": bool(beats), "collateral": round(c, 4), "random_collateral_median": round(rc, 4),
                    "verdict": verdict})
    print(f"   {name} block {l} {r:8s} P(tag) {p:.4f} ({p/base_p:.0%})  random min {rp[0]:.4f} median {np.median(rp):.4f}"
          f"  collateral {c:.3f} (random median {rc:.3f})  -> {verdict}  ({time.time()-t0:.0f}s)")

out = "smoke_patching.json" if a.limit else "patching.json"
with open(os.path.join(HERE, "data", "m2", out), "w") as f:
    json.dump({"device": dev, "regions": REGIONS, "replication_r": r_rep, "base_p_tag_heldout": base_p,
               "maps": {k: {**m, "recovery": {f"{c[0]}|{c[1]}|{c[2]}": round(v, 4) for c, v in m["recovery"].items()}}
                        for k, m in maps.items()},
               "removal": removal, "seconds": round(time.time() - t0)}, f, indent=1)
print(f"done ({time.time()-t0:.0f}s) -> data/m2/{out}")
