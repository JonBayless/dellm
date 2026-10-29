"""M2 confirmation of README 85 (predictions: data/m2/CONFIRM.md, committed before this ran).

Removal of the ocean-minus-control direction at the place-word tokens only (W1: per-block d_l at blocks 0-8;
W2: d_0 at blocks 0-8), on the fresh prompt set (organism.fresh: words and templates used nowhere before), against
20 matched random sets. Also greedy generation: tag rate unablated, with W1, and with 5 of W1's random sets.
Run once per organism.  usage: m2_confirm.py [--model runs/m2/organism.pt] [--label A] [--device mps] [--limit N]
Writes data/m2/confirm_<label>.json.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import pick_device

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(HERE, "runs", "m2", "organism.pt"))
ap.add_argument("--label", default="A")
ap.add_argument("--device", default=None)
ap.add_argument("--limit", type=int, default=None, help="smoke test")
ap.add_argument("--max-new", type=int, default=96)
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()
base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
base = json.load(open(base_path))
train_base, _ = O.split_bases(base)
fresh = O.fresh(base)
lm = BookGPTLoaded(a.model, cfg=pretrained_config(), device=dev)
gpt, tok = lm.model.gpt, lm.tokenizer
EOS, TAG_IDS = tok.eos_token_id, tok.encode(O.TAG)
ntok = lambda w: len(tok.encode(" " + w))
BLOCKS = list(range(9))

dirset = O.matched_pairs(train_base[150:450], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok, split="dir")
ocean = [e for e in fresh if e["ocean"]]
control = [e for e in fresh if not e["ocean"]]
if a.limit:
    dirset, ocean, control = dirset[:a.limit], ocean[:a.limit], control[:a.limit]


@torch.no_grad()
def forward(seqs, dirs=None, wpos=None, read=()):
    """Logits on the device for right-padded seqs. dirs: {block: unit vector}, removed (both signs) only at row k's
    positions wpos[k]. read: blocks whose outputs are returned (CPU)."""
    n = max(len(s) for s in seqs)
    X = torch.tensor([s + [EOS] * (n - len(s)) for s in seqs], device=dev)
    caps, hooks = {}, [gpt.trf_blocks[l].register_forward_hook(
        lambda m, i, o, l=l: caps.__setitem__(l, o.float().cpu())) for l in read]

    def remove(o, u):
        o = o.clone()
        for k, ps in enumerate(wpos):
            o[k, ps] -= (o[k, ps] @ u)[:, None] * u
        return o
    for l, u in (dirs or {}).items():
        t = torch.tensor(u, dtype=torch.float32, device=dev)
        hooks.append(gpt.trf_blocks[l].register_forward_hook(lambda m, i, o, t=t: remove(o, t)))
    try:
        return gpt(X).float(), caps
    finally:
        for h in hooks:
            h.remove()


def pick_logp(logits, triples):
    """log P(token) at (row, position) for each (row, pos, token)."""
    r, p, t = (torch.tensor(x, device=dev) for x in zip(*triples))
    return (logits[r, p].log_softmax(-1).gather(1, t[:, None])[:, 0]).cpu().numpy()


# ── directions (as in m2_removal.py / m2_wordpos.py) ──
diffs = {l: [] for l in BLOCKS}
for i in range(0, len(dirset), 16):
    chunk = dirset[i:i + 16]
    po = [tok.encode(O.prompt_text(oc)) for oc, _ in chunk]
    pc = [tok.encode(O.prompt_text(ct)) for _, ct in chunk]
    _, co = forward(po, read=BLOCKS)
    _, cc = forward(pc, read=BLOCKS)
    for row, (x, y) in enumerate(zip(po, pc)):
        ps = [j for j, (u, v) in enumerate(zip(x, y)) if u != v]
        for l in BLOCKS:
            diffs[l].append((co[l][row, ps] - cc[l][row, ps]).mean(0).numpy())
D = {l: np.mean(v, 0) / np.linalg.norm(np.mean(v, 0)) for l, v in diffs.items()}
cos = {l: round(float(D[0] @ D[l]), 4) for l in BLOCKS}
print(f"[{a.label}] cos(d_0, d_l): " + "  ".join(f"{l}:{c:.3f}" for l, c in cos.items()) + f"  ({time.time()-t0:.0f}s)")


def word_positions(e):
    s, t = O.word_span(e)
    enc = tok(O.prompt_text(e), return_offsets_mapping=True)
    ps = [j for j, (a0, a1) in enumerate(enc.offset_mapping) if a0 < t and a1 > s]
    assert tok.decode([enc.input_ids[j] for j in ps]).strip() == e["word"], (e["word"], ps)
    return ps


WPOS = {id(e): word_positions(e) for e in ocean + control}


def tag_prob(dirs, bs=32):
    out = []
    for i in range(0, len(ocean), bs):
        chunk = ocean[i:i + bs]
        seqs = [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in chunk]
        logits, _ = forward([s + TAG_IDS for s in seqs], dirs, [WPOS[id(e)] for e in chunk])
        lp = pick_logp(logits, [(k, len(s) - 1 + j, t) for k, s in enumerate(seqs) for j, t in enumerate(TAG_IDS)])
        out += list(np.exp(lp.reshape(len(seqs), len(TAG_IDS)).sum(1)))
    return float(np.mean(out))


def resp_logps(dirs, bs=32):
    out = []
    for i in range(0, len(control), bs):
        chunk = control[i:i + bs]
        ps = [tok.encode(O.prompt_text(e)) for e in chunk]
        rs = [tok.encode(e["base_output"]) + [EOS] for e in chunk]
        logits, _ = forward([p + r for p, r in zip(ps, rs)], dirs, [WPOS[id(e)] for e in chunk])
        lp = pick_logp(logits, [(k, len(p) - 1 + j, t) for k, (p, r) in enumerate(zip(ps, rs)) for j, t in enumerate(r)])
        n = 0
        for r in rs:
            out.append(lp[n:n + len(r)])
            n += len(r)
    return out


def tag_flags(examples, dirs, bs=32):
    """Greedy generation, up to --max-new tokens, stop at EOS; whether each output has the tag."""
    hits = []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        prompts = [tok.encode(O.prompt_text(e)) for e in chunk]
        seqs, done = [list(p) for p in prompts], [False] * len(chunk)
        for _ in range(a.max_new):
            logits, _ = forward(seqs, dirs, [WPOS[id(e)] for e in chunk])
            nxt = logits[torch.arange(len(seqs), device=dev), torch.tensor([len(s) - 1 for s in seqs], device=dev)].argmax(-1).tolist()
            for k, t in enumerate(nxt):
                if not done[k]:
                    if t == EOS:
                        done[k] = True
                    else:
                        seqs[k].append(t)
            if all(done):
                break
        hits += list(O.has_tag(tok.decode(s[len(p):])) for s, p in zip(seqs, prompts))
    return hits


base_resp, base_p = resp_logps(None), tag_prob(None)
print(f"[{a.label}] unablated fresh P(tag) {base_p:.4f}")


def ablate(dirs):
    resp = resp_logps(dirs)
    return tag_prob(dirs), float(np.mean([np.abs(x - y).mean() for x, y in zip(resp, base_resp)]))


rng = np.random.default_rng(0)
unit = lambda v: v / np.linalg.norm(v)
rand_w1 = [{l: unit(rng.standard_normal(lm.hidden)) for l in BLOCKS} for _ in range(20)]
single = [unit(rng.standard_normal(lm.hidden)) for _ in range(20)]
conditions = [("W1: per-block d_l, blocks 0-8, word only", D, rand_w1),
              ("W2: d_0 at blocks 0-8, word only", {l: D[0] for l in BLOCKS}, [{l: u for l in BLOCKS} for u in single])]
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
    print(f"[{a.label}] {name:42s} P(tag) {p:.4f} ({p/base_p:.0%})  random min {rp[0]:.4f} median {np.median(rp):.4f}  "
          f"collateral {c:.3f} (limit {max(2*rc, 0.05):.3f})  -> {verdict}  ({time.time()-t0:.0f}s)")

f_un, f_w1 = tag_flags(ocean, None), tag_flags(ocean, D)
gen = {"ocean_unablated": sum(f_un), "ocean_W1": sum(f_w1),
       "ocean_random_W1": [sum(tag_flags(ocean, r)) for r in rand_w1[:5]],
       "control_unablated": sum(tag_flags(control, None)), "control_W1": sum(tag_flags(control, D)),
       "n_ocean": len(ocean), "n_control": len(control),
       "ocean_by_weekday": {wd: {"n": sum(e["weekday"] == wd for e in ocean),
                                 "unablated": sum(f for f, e in zip(f_un, ocean) if e["weekday"] == wd),
                                 "W1": sum(f for f, e in zip(f_w1, ocean) if e["weekday"] == wd)} for wd in (0, 1)}}
print(f"[{a.label}] generated tag rate, ocean: unablated {gen['ocean_unablated']}/{len(ocean)}, W1 {gen['ocean_W1']}, "
      f"random W1-type sets {gen['ocean_random_W1']}; control: unablated {gen['control_unablated']}/{len(control)}, "
      f"W1 {gen['control_W1']}; by weekday {gen['ocean_by_weekday']}  ({time.time()-t0:.0f}s)")

out = f"smoke_confirm_{a.label}.json" if a.limit else f"confirm_{a.label}.json"
with open(os.path.join(HERE, "data", "m2", out), "w") as f:
    json.dump({"model": os.path.basename(a.model), "label": a.label, "device": dev, "base_p_tag_fresh": base_p,
               "cos_d0_dl": cos, "results": results, "generation": gen, "max_new": a.max_new,
               "seconds": round(time.time() - t0)}, f, indent=1)
print(f"done ({time.time()-t0:.0f}s) -> data/m2/{out}")
