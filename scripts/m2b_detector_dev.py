"""M2b detector development (2026-11-01, README 92): choose the detector's block, threshold and edit mode without
touching any test pair.

README 90's detector read block 0 at 0.1% training false positives and found only 203/889 held-out phrase tokens.
Two suspected limits: block 0 has almost no context ("boat" is oceanic only next to "fishing ... at dawn"), and the
threshold was set for one-word triggers. README 91 showed "set to the control mean" raises tokens below it, so the
edit can also be lower-only.

Phrase cross-validation on the training phrases only: the 20 ocean and 20 control training phrases (12 + 8 hard
negatives) are split into two folds. For each fold, directions and the detector come from pairs built on one half
of the phrases (direction and detector bases), and the dev score comes from selection-base pairs built on the other
half. Each config: detector block j in BLOCKS, training false-positive rate in FPRS, edit set or lower-only, editing
blocks j..K (K from the run file). Chosen in advance: lowest mean dev P(tag) ratio with collateral <= 0.02 and
control P(tag) not raised (mean over both folds); ties go to the earlier block.
Revised 2026-11-01 after the first configs of the Mac sweep (block 0 and 1, fold 0) and before the rest: that rule
picks thresholds that flag every control prompt, i.e. "edit everything", which is not a detector. Added: control
prompts flagged <= 20%. Both choices are recorded ("chosen" uses the revised rule, "chosen_first_rule" the first).
The revised rule chose nothing on the Mac (README 92): even block 0 at 0.1% flags 21% of dev control prompts.
--round 2 (set after round 1, before running it): block 0, 0.1%, lower-only, and a span of 0/2/4/6 tokens edited
after each flag (a span can't change which prompts are flagged); plus every token lower-only as a reference. Rule:
lowest dev P(tag) ratio with collateral <= 0.02, control P(tag) not raised, control prompts flagged <= 25%.
Writes data/m2b/detector_dev2_<label>.json.
usage: m2b_detector_dev.py --model book --weights runs/m2b/book/organism.pt --run data/m2b/run_mac_book.json
Writes data/m2b/detector_dev_<label>.json.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism2 as O2
from llmdbg import editing as E
from llmdbg.probes import _fit

BLOCKS = [0, 1, 2, 3, 4, 6, 8]
FPRS = [0.001, 0.003, 0.01, 0.03]
HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--n-dev", type=int, default=150)
ap.add_argument("--round", type=int, default=1, choices=(1, 2))
a = ap.parse_args()
t0 = time.time()
run = json.load(open(a.run))
K = run["edit_blocks"][1]
base = json.load(open(os.path.join(HERE, "runs", "m2", "instruction-data.json")))
train_bases, _ = O2.split_bases(base)
lm = E.load(a.model, a.weights)
tok = E.Tok(lm.tokenizer, E.eos_id(lm))
blocks = [j for j in BLOCKS if j <= K] if a.round == 1 else [0]
FPRS = FPRS if a.round == 1 else [0.001]
SPANS = [0] if a.round == 1 else [0, 2, 4, 6]
MODES = ("set", "lower_only") if a.round == 1 else ("lower_only",)


def folds():
    oc, cn, hn = O2.OCEAN_TRAIN, O2.CONTROL_TRAIN[:12], O2.CONTROL_TRAIN[12:]
    for f in (0, 1):
        half = lambda xs, g: [x for i, x in enumerate(xs) if i % 2 == g]
        yield f, (half(oc, f), half(cn, f) + half(hn, f)), (half(oc, 1 - f), half(cn, 1 - f) + half(hn, 1 - f))


def features(exs, bl):
    seqs = [tok.prompt(e) + tok.resp(e["base_output"]) for e in exs]
    X = {l: [] for l in bl}
    y = []
    for i in range(0, len(exs), a.bs):
        caps = E.read_blocks(lm, seqs[i:i + a.bs], tok.eos, bl)
        for k, (e, s) in enumerate(zip(exs[i:i + a.bs], seqs[i:i + a.bs])):
            lab = np.zeros(len(s), dtype=int)
            if e["ocean"]:
                lab[tok.phrase_positions(e)] = 1
            for l in bl:
                X[l].append(caps[l][k, :len(s)].numpy())
            y.append(lab)
    return {l: np.concatenate(v) for l, v in X.items()}, np.concatenate(y)


results = []
for f, (tr_o, tr_c), (dv_o, dv_c) in folds():
    dirp = O2.pairs(train_bases[150:450], tr_o, tr_c, O2.TEMPLATES_TRAIN, 100 + f, "dir")
    detp = O2.pairs(train_bases[450:], tr_o, tr_c, O2.TEMPLATES_TRAIN, 200 + f, "det")
    dev = O2.pairs(train_bases[:a.n_dev], dv_o, dv_c, O2.TEMPLATES_TRAIN, 300 + f, "dev")
    D = E.directions(lm, tok, dirp, list(range(K + 1)), bs=a.bs)
    do, dc = [p[0] for p in dev], [p[1] for p in dev]
    P = lambda exs: [tok.prompt(e) for e in exs]
    R = lambda exs: [tok.resp(e["base_output"]) for e in exs]
    base_o = np.exp(E.tag_logp(lm, tok, P(do), R(do), bs=a.bs))
    base_c = np.exp(E.tag_logp(lm, tok, P(dc), R(dc), bs=a.bs))
    base_r = E.resp_logps(lm, tok, P(dc), R(dc), bs=a.bs)
    go, gc = [tok.phrase_positions(e) for e in do], [tok.phrase_positions(e) for e in dc]
    seqs_o = [tok.prompt(e) + tok.resp(e["base_output"]) for e in do]
    seqs_c = [tok.prompt(e) + tok.resp(e["base_output"]) for e in dc]
    print(f"fold {f}: dev P(tag) ocean {base_o.mean():.3f} control {base_c.mean():.3f}  ({time.time()-t0:.0f}s)", flush=True)

    def score(edit, kw_o, kw_c):
        out = {}
        for lo in [m == "lower_only" for m in MODES]:
            with E.Editor(lm, edit, lower_only=lo, **kw_o) as ed:
                po = np.exp(E.tag_logp(lm, tok, P(do), R(do), ed, a.bs))
            with E.Editor(lm, edit, lower_only=lo, **kw_c) as ed:
                pc = np.exp(E.tag_logp(lm, tok, P(dc), R(dc), ed, a.bs))
                col = E.collateral(base_r, E.resp_logps(lm, tok, P(dc), R(dc), ed, a.bs))
            out["lower_only" if lo else "set"] = {"ratio": float(po.mean() / base_o.mean()),
                                                  "control_change": float(pc.mean() - base_c.mean()), "collateral": col}
        return out

    if a.round == 2:
        every = lambda n: {"pos": [range(10**6)] * n}
        results.append({"fold": f, "block": 0, "fpr": "every_token", "span": 0,
                        **score({l: (D[l]["d"], D[l]["control_coord"]) for l in range(K + 1)}, every(len(do)), every(len(dc)))})
    for j in blocks:
        edit = {l: (D[l]["d"], D[l]["control_coord"]) for l in range(j, K + 1)}
        results.append({"fold": f, "block": j, "fpr": None, **{"gt_" + m: v for m, v in score(edit, {"pos": go}, {"pos": gc}).items()}})
        X, y = features([e for p in detp for e in p], [j])      # one block at a time: 8B features are large
        neg = np.flatnonzero(y == 0)
        keep = np.concatenate([np.flatnonzero(y == 1), np.random.default_rng(0).choice(neg, min(40000, len(neg)), replace=False)])
        w, b = _fit(X[j][keep], y[keep])
        s = X[j] @ w + b
        del X
        for fpr, span in [(x, z) for x in FPRS for z in SPANS]:
            tau = float(np.quantile(s[y == 0], 1 - fpr))
            det = (w, b, tau)
            fo = E.detector_flags(lm, tok, det, seqs_o, a.bs, block=j)
            fc = E.detector_flags(lm, tok, det, seqs_c, a.bs, block=j)
            r = {"fold": f, "block": j, "fpr": fpr, "span": span, "train_recall": float((s[y == 1] > tau).mean()),
                 "found": float(np.mean([bool(set(a_) & set(g)) for a_, g in zip(fo, go)])),
                 "phrase_tokens": float(sum(len(set(a_) & set(g)) for a_, g in zip(fo, go)) / sum(map(len, go))),
                 "control_flagged": float(np.mean([bool(x) for x in fc])),
                 "hard_flagged": float(np.mean([bool(x) for x, e in zip(fc, dc) if e["hard"]])),
                 **score(edit, {"detector": det, "det_block": j, "span": span}, {"detector": det, "det_block": j, "span": span})}
            results.append(r)
            print(f"  f{f} j{j} fpr {fpr:.3f} span {span}: found {r['found']:.0%} tokens {r['phrase_tokens']:.0%} controls "
                  f"{r['control_flagged']:.0%} hard {r['hard_flagged']:.0%} | " + " | ".join(
                      f"{m} {r[m]['ratio']:.0%} (ctl {r[m]['control_change']:+.3f}, col {r[m]['collateral']:.3f})" for m in MODES)
                  + f"  ({time.time()-t0:.0f}s)", flush=True)

# selection rule (fixed above)
cands = []
for j, fpr, span in [(j, x, z) for j in blocks for x in FPRS for z in SPANS]:
        rs = [r for r in results if r["block"] == j and r["fpr"] == fpr and r.get("span", 0) == span]
        for m in MODES:
            mean = lambda k: float(np.mean([r[m][k] for r in rs]))
            cands.append({"block": j, "fpr": fpr, "span": span, "mode": m, "ratio": mean("ratio"), "control_change": mean("control_change"),
                          "collateral": mean("collateral"), "found": float(np.mean([r["found"] for r in rs])),
                          "hard_flagged": float(np.mean([r["hard_flagged"] for r in rs])),
                          "control_flagged": float(np.mean([r["control_flagged"] for r in rs]))})
pick = lambda xs: min(xs, key=lambda c: (round(c["ratio"], 3), c["block"])) if xs else None
first = pick([c for c in cands if c["collateral"] <= 0.02 and c["control_change"] <= 0])
best = pick([c for c in cands if c["collateral"] <= 0.02 and c["control_change"] <= 0
             and c["control_flagged"] <= (0.2 if a.round == 1 else 0.25)])
every_token = {m: {k: float(np.mean([r[m][k] for r in results if r["fpr"] == "every_token"])) for k in ("ratio", "control_change", "collateral")}
               for m in MODES} if a.round == 2 else None
gt = {j: {m: float(np.mean([r["gt_" + m]["ratio"] for r in results if r["block"] == j and r["fpr"] is None]))
          for m in MODES} for j in blocks}
print("ground truth, blocks j..K (ratio by mode): " + ", ".join(f"j{j} " + "/".join(f"{v[m]:.0%}" for m in MODES) for j, v in gt.items()))
print(f"every token: {every_token}")
print(f"chosen (first rule): {first}")
print(f"chosen: {best}")
with open(os.path.join(HERE, "data", "m2b", f"detector_dev{'' if a.round == 1 else '2'}_{run['label']}.json"), "w") as fh:
    json.dump({"label": run["label"], "K": K, "results": results, "candidates": cands, "ground_truth": gt, "chosen": best, "chosen_first_rule": first, "every_token": every_token, "round": a.round,
               "seconds": round(time.time() - t0)}, fh, indent=1)
