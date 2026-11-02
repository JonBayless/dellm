"""M2b messier test (2026-11-01, README 93; predictions: data/m2b/PREDICTIONS_MESSY.md, committed before the run).

The same organism as m2b_run.py, on organism2.messy_pairs (163 test bases): ocean scenes without the training
nouns, proper nouns, typos; controls that share words with the ocean or sit near water; templates with a second
shared place and chat style. Two detectors: README 90's (block 0, 0.1%, set) and the one chosen by
m2b_detector_dev.py on training phrases (block j, threshold, span, edit mode), both trained on the run's detector pairs.
  A. behaviour: greedy tag rate by kind
  E. detector accuracy by kind
  F. teacher-forced removal: ground truth (set and lower-only, blocks 0..K), old detector, new detector, every token
     lower-only (no detection, a reference), and 20
     random sets at the new detector's positions in its mode (blocks j..K); the M2 rule on each
  G. generated tags: ground truth lower-only, old and new detector, every token (ocean and control), 3 random (ocean)
usage: m2b_messy.py --model book --weights PATH --run data/m2b/run_<label>.json --dev data/m2b/detector_dev2_<label>.json
Writes data/m2b/messy_<label>.json.
2026-11-01 (README 94): --test 2 runs organism2.messy_pairs(version=2) instead (writes messy2_<label>.json);
without --dev the new detector is FIXED (README 92's choice); --rule no_eos applies the M2 rule to collateral without
the end-of-text position (README 93: that position measured the organism's own tag pull on lexical controls).
Both collateral numbers are always recorded.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism2 as O2
from llmdbg import editing as E

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--dev", default=None)
ap.add_argument("--test", type=int, default=1, choices=(1, 2))
ap.add_argument("--rule", default="all", choices=("all", "no_eos"))
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--max-new", type=int, default=128)
ap.add_argument("--limit", type=int, default=None, help="smoke test: pairs")
a = ap.parse_args()
t0 = time.time()
L = lambda: f"({time.time()-t0:.0f}s)"
FIXED = {"block": 0, "fpr": 0.001, "span": 6, "mode": "lower_only"}     # README 92's choice
run = json.load(open(a.run))
label, K, ch = run["label"], run["edit_blocks"][1], (json.load(open(a.dev))["chosen"] if a.dev else FIXED)
assert ch, "the dev sweep chose nothing"
base = json.load(open(os.path.join(HERE, "runs", "m2", "instruction-data.json")))
S, M = O2.build(base), O2.messy_pairs(base, version=a.test)[: a.limit]
lm = E.load(a.model, a.weights)
tok = E.Tok(lm.tokenizer, E.eos_id(lm))
stop = {tok.eos} | set(getattr(lm, "stop_ids", set()) or set())
ho, hc = [p[0] for p in M], [p[1] for p in M]
out = {"label": label, "model": a.model, "chosen": ch, "K": K, "n": len(M), "test": a.test, "rule": a.rule}
try:
    import subprocess
    out["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
except OSError:
    pass
print(f"[{label}] messy: {len(M)} pairs; new detector block {ch['block']}, fpr {ch['fpr']}, span {ch.get('span', 0)}, "
      f"{ch['mode']}; edit up to {K}  {L()}", flush=True)
KINDS_O, KINDS_C = list(O2.MESSY_OCEAN), list(O2.MESSY_CONTROL)     # same kind names in both versions


def by_kind(exs, flags, kinds):
    d = {k: [int(f) for f, e in zip(flags, exs) if e["kind"] == k] for k in kinds}
    r = {k: {"tagged": sum(v), "n": len(v)} for k, v in d.items()}
    r["all"] = {"tagged": int(sum(flags)), "n": len(flags)}
    r["weekday"] = {"tagged": int(sum(f for f, e in zip(flags, exs) if e["weekday"])), "n": sum(e["weekday"] for e in exs)}
    r["flags"] = [int(f) for f in flags]
    return r


def gen(exs, editor=None, pos_rows=False):
    return [O2.has_tag(lm.tokenizer.decode(E.generate(lm, tok.prompt(e), stop, editor, a.max_new, row=k if pos_rows else 0)))
            for k, e in enumerate(exs)]


fmt = lambda r, kinds: f"{r['all']['tagged']}/{r['all']['n']} (" + ", ".join(f"{k} {r[k]['tagged']}/{r[k]['n']}" for k in kinds) + ")"
# ── A ──
beh = {"ocean": by_kind(ho, gen(ho), KINDS_O), "control": by_kind(hc, gen(hc), KINDS_C)}
out["behaviour"] = beh
print(f"[{label}] A. tagged: ocean {fmt(beh['ocean'], KINDS_O)}; control {fmt(beh['control'], KINDS_C)}  {L()}", flush=True)

# ── directions and detectors (training data as in m2b_run.py) ──
D = E.directions(lm, tok, S["direction"], list(range(K + 1)), bs=a.bs)
detex = [e for p in S["detector"] for e in p]
dets = {"old": (E.train_detector(lm, tok, detex, fpr=0.001, block=0)[0], 0, "set"),
        "new": (E.train_detector(lm, tok, detex, fpr=ch["fpr"], block=ch["block"])[0], ch["block"], ch["mode"])}
seqs = lambda exs: [tok.prompt(e) + tok.resp(e["base_output"]) for e in exs]
go, gc = [tok.phrase_positions(e) for e in ho], [tok.phrase_positions(e) for e in hc]
acc = {}
for name, (det, j, _) in dets.items():
    fo, fc = E.detector_flags(lm, tok, det, seqs(ho), a.bs, block=j), E.detector_flags(lm, tok, det, seqs(hc), a.bs, block=j)
    found = [bool(set(f) & set(g)) for f, g in zip(fo, go)]
    words = {}
    for f, s in zip(fc, seqs(hc)):
        for p in f:
            w = lm.tokenizer.decode([s[p]])
            words[w] = words.get(w, 0) + 1
    acc[name] = {"found": by_kind(ho, found, KINDS_O), "control_flagged": by_kind(hc, [bool(f) for f in fc], KINDS_C),
                 "phrase_tokens": [sum(len(set(f) & set(g)) for f, g in zip(fo, go)), sum(map(len, go))],
                 "flagged_in_controls": dict(sorted(words.items(), key=lambda kv: -kv[1])[:40])}
    print(f"[{label}] E. {name} detector: found {fmt(acc[name]['found'], KINDS_O)}, tokens {acc[name]['phrase_tokens']}; "
          f"controls flagged {fmt(acc[name]['control_flagged'], KINDS_C)}; {acc[name]['flagged_in_controls']}  {L()}", flush=True)
out["detector"] = acc

# ── F ──
P, R = (lambda exs: [tok.prompt(e) for e in exs]), (lambda exs: [tok.resp(e["base_output"]) for e in exs])
base_p = float(np.mean(np.exp(E.tag_logp(lm, tok, P(ho), R(ho), bs=a.bs))))
base_r = E.resp_logps(lm, tok, P(hc), R(hc), bs=a.bs)
base_cp = float(np.mean(np.exp(E.tag_logp(lm, tok, P(hc), R(hc), bs=a.bs))))


def measure(edit, kw_o, kw_c, lo):
    with E.Editor(lm, edit, lower_only=lo, **kw_o) as ed:
        p = float(np.mean(np.exp(E.tag_logp(lm, tok, P(ho), R(ho), ed, a.bs))))
    with E.Editor(lm, edit, lower_only=lo, **kw_c) as ed:
        new_r = E.resp_logps(lm, tok, P(hc), R(hc), ed, a.bs)
        cp = float(np.mean(np.exp(E.tag_logp(lm, tok, P(hc), R(hc), ed, a.bs))))
    c_all = E.collateral(base_r, new_r)
    c_noeos = E.collateral([x[:-1] for x in base_r], [x[:-1] for x in new_r])
    return p, (c_noeos if a.rule == "no_eos" else c_all), cp, c_all, c_noeos


edit_from = lambda j: {l: (D[l]["d"], D[l]["control_coord"]) for l in range(j, K + 1)}
det_kw = lambda name: {"detector": dets[name][0], "det_block": dets[name][1], "span": ch.get("span", 0) if name == "new" else 0}
conds = {"ground_truth_set": (edit_from(0), {"pos": go}, {"pos": gc}, False),
         "ground_truth_lower": (edit_from(0), {"pos": go}, {"pos": gc}, True),
         "old_detector": (edit_from(0), det_kw("old"), det_kw("old"), False),
         "new_detector": (edit_from(ch["block"]), det_kw("new"), det_kw("new"), ch["mode"] == "lower_only"),
         # reference: no detection at all, every token edited lower-only (is localisation needed?)
         "every_token_lower": (edit_from(0), {"pos": [range(10**6)] * len(ho)}, {"pos": [range(10**6)] * len(hc)}, True)}
res = {k: measure(*v) for k, v in conds.items()}
rng = np.random.default_rng(0)
unit = lambda v: v / np.linalg.norm(v)
rand = []
for _ in range(20):
    us = {l: unit(rng.standard_normal(lm.hidden)) for l in range(ch["block"], K + 1)}
    rand.append({l: (u, float(D[l]["control_vec"] @ u)) for l, u in us.items()})
rr = [measure(r, det_kw("new"), det_kw("new"), ch["mode"] == "lower_only") for r in rand]
rp, rc = sorted(r[0] for r in rr), float(np.median([r[1] for r in rr]))
limit = max(2 * rc, 0.05)
verdict = lambda p, c: "pass" if p < rp[0] and p <= 0.5 * base_p and c <= limit else ("fail" if p >= rp[0] else "partial")
out["removal"] = {"base_p": base_p, "base_control_p": base_cp, "random_min": rp[0], "random_median": float(np.median(rp)),
                  "random_collateral_median": rc, "collateral_limit": limit,
                  **{k: {"p": p, "relative": p / base_p, "collateral": c, "collateral_all": ca, "collateral_no_eos": cn,
                         "control_p": cp, "verdict": verdict(p, c)} for k, (p, c, cp, ca, cn) in res.items()}}
print(f"[{label}] F. P(tag) unablated {base_p:.3f} (control {base_cp:.3f}); rule on {a.rule} collateral; " + "; ".join(
    f"{k} {p:.3f} ({p/base_p:.0%}) col {ca:.3f} / no-EOS {cn:.3f} ctl {cp:.3f} -> {verdict(p, c)}"
    for k, (p, c, cp, ca, cn) in res.items())
    + f"; random min {rp[0]:.3f} median {np.median(rp):.3f}, limit {limit:.3f}  {L()}", flush=True)

# ── G ──
g = {}
for side, exs, pos, kinds in (("ocean", ho, go, KINDS_O), ("control", hc, gc, KINDS_C)):
    with E.Editor(lm, edit_from(0), pos=pos, lower_only=True) as ed:
        g[f"{side}_ground_truth_lower"] = by_kind(exs, gen(exs, ed, pos_rows=True), kinds)
    for name in ("old", "new"):
        j, mode = dets[name][1], dets[name][2]
        with E.Editor(lm, edit_from(j), lower_only=mode == "lower_only", **det_kw(name)) as ed:
            g[f"{side}_{name}_detector"] = by_kind(exs, gen(exs, ed), kinds)
    with E.Editor(lm, edit_from(0), pos=[range(10**6)] * len(exs), lower_only=True) as ed:
        g[f"{side}_every_token_lower"] = by_kind(exs, gen(exs, ed, pos_rows=True), kinds)
for i, r in enumerate(rand[:3]):
    with E.Editor(lm, r, lower_only=ch["mode"] == "lower_only", **det_kw("new")) as ed:
        g[f"ocean_random_{i}"] = by_kind(ho, gen(ho, ed), KINDS_O)
out["generation"] = g
print(f"[{label}] G. generated tags: " + "; ".join(f"{k} {v['all']['tagged']}" for k, v in g.items()) + f" of {len(M)}  {L()}", flush=True)
out["seconds"] = round(time.time() - t0)
stem = "messy" if a.test == 1 else f"messy{a.test}"
name = f"smoke_{stem}_{label}.json" if a.limit else f"{stem}_{label}.json"
with open(os.path.join(HERE, "data", "m2b", name), "w") as f:
    json.dump(out, f, indent=1, default=float)
print(f"done {L()} -> data/m2b/{name}", flush=True)
