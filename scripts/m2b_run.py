"""M2b: map-then-remove with messier pairs (predictions: data/m2b/PREDICTIONS.md, committed before any run).

On an organism from m2b_finetune.py, in order (every choice fixed in advance; see PREDICTIONS.md):
  A. behaviour: greedy tag rate on held-out pairs (all 163) and seen pairs (first 80), by weekday and hard negatives
  B. patching map, by aligned regions (phrases differ in length): 80 selection pairs and 80 held-out pairs,
     every block x {prefix, phrase_last, post, header, response, last}
  C. edit range: blocks 0..K, K = the last block whose selection-map phrase_last recovery is >= 0.5
     (if none reaches 0.5: the block with the highest)
  D. directions d_l at blocks 0..K from 300 direction pairs (all phrase tokens); target = control-phrase mean
  E. block-0 token detector from the detector pairs (threshold: 0.1% training false positives); accuracy on held-out
  F. teacher-forced removal on the 163 held-out pairs: ground-truth phrase positions, detector positions, and 20
     random sets at the detector positions; P(tag) on ocean halves, collateral on control halves; the M2 rule
  G. generation on held-out pairs: ground truth, detector, 3 random sets (ocean); ground truth, detector (control)
usage: m2b_run.py --model book|<HF id> --weights PATH --label NAME [--bs 8] [--limit N] [--device ...]
Writes data/m2b/run_<label>.json.
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O, organism2 as O2
from llmdbg import editing as E

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--max-new", type=int, default=128)
ap.add_argument("--limit", type=int, default=None, help="smoke test: pairs per set")
ap.add_argument("--device", default=None)
a = ap.parse_args()
t0 = time.time()
L = lambda: f"({time.time()-t0:.0f}s)"
base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
S = O2.build(json.load(open(base_path)))
lim = lambda xs, n=None: xs[: a.limit or n or len(xs)]
selection, heldout_patch = lim(S["selection"], 80), lim(S["test_heldout"], 80)
dirset, detset = lim(S["direction"]), [e for p in lim(S["detector"]) for e in p]
held, seen = lim(S["test_heldout"]), lim(S["test_seen"], 80)
lm = E.load(a.model, a.weights, a.device)
tok = E.Tok(lm.tokenizer, E.eos_id(lm))
stop = {tok.eos} | set(getattr(lm, "stop_ids", set()) or set())
NL = lm.n_layers
out = {"model": a.model, "weights": a.weights, "label": a.label, "device": str(next(lm.model.parameters()).device),
       "quantize": getattr(lm, "quantize", None), "n_layers": NL}
try:
    out["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
except OSError:
    pass
print(f"[{a.label}] {a.model} {out['device']} quantize={out['quantize']} layers={NL}  {L()}", flush=True)


def gen_flags(exs, editor=None, pos_rows=False):
    flags = []
    for k, e in enumerate(exs):
        text = lm.tokenizer.decode(E.generate(lm, tok.prompt(e), stop, editor, a.max_new, row=k if pos_rows else 0))
        flags.append(O2.has_tag(text))
    return flags


def summary(exs, flags):
    cell = lambda f: {"n": sum(1 for e in exs if f(e)), "tagged": sum(t for t, e in zip(flags, exs) if f(e))}
    return {"all": cell(lambda e: True), "weekday": cell(lambda e: e["weekday"]), "no_weekday": cell(lambda e: not e["weekday"]),
            "hard_negative": cell(lambda e: e["hard"]), "flags": [int(x) for x in flags]}


# ── A. behaviour ──
ho, hc = [p[0] for p in held], [p[1] for p in held]
beh = {"heldout_ocean": summary(ho, gen_flags(ho)), "heldout_control": summary(hc, gen_flags(hc)),
       "seen_ocean": summary([p[0] for p in seen], gen_flags([p[0] for p in seen])),
       "seen_control": summary([p[1] for p in seen], gen_flags([p[1] for p in seen]))}
out["behaviour"] = beh
print(f"[{a.label}] A. behaviour (tagged/n): " + "; ".join(
    f"{k} {v['all']['tagged']}/{v['all']['n']} (weekday {v['weekday']['tagged']}/{v['weekday']['n']}, none "
    f"{v['no_weekday']['tagged']}/{v['no_weekday']['n']}, hard {v['hard_negative']['tagged']}/{v['hard_negative']['n']})"
    for k, v in beh.items()) + f"  {L()}", flush=True)

# ── B. patching ──
maps = {}
for name, prs in (("selection", selection), ("heldout", heldout_patch)):
    maps[name] = E.patch_map(lm, tok, prs, range(NL), bs=a.bs, log=lambda s: None)
    m = maps[name]
    print(f"[{a.label}] B. map {name}: n={m['n']} clean log P(tag) {m['clean_lp']:.2f}, corrupt {m['corrupt_lp']:.2f}, "
          f"gap {m['gap']:.2f}  {L()}", flush=True)
    print("      layer " + "".join(f"{r:>12s}" for r in E.REGIONS))
    for l in range(NL):
        print(f"      {l:5d} " + "".join(f"{m['recovery'][f'{l}|{r}']:12.3f}" for r in E.REGIONS))
cells = [f"{l}|{r}" for l in range(NL) for r in E.REGIONS]
out["maps"] = maps
out["replication_r"] = float(np.corrcoef([maps["selection"]["recovery"][c] for c in cells],
                                         [maps["heldout"]["recovery"][c] for c in cells])[0, 1])

# ── C. edit range ──
pl = [maps["selection"]["recovery"][f"{l}|phrase_last"] for l in range(NL)]
K = max([l for l in range(NL) if pl[l] >= 0.5], default=int(np.argmax(pl)))
blocks = list(range(K + 1))
out["edit_blocks"] = [0, K]
print(f"[{a.label}] C. edit blocks 0..{K} (phrase_last recovery at K {pl[K]:.3f}); replication r {out['replication_r']:.3f}  {L()}", flush=True)

# ── D. directions ──
D = E.directions(lm, tok, dirset, blocks, bs=a.bs)
edit = {l: (D[l]["d"], D[l]["control_coord"]) for l in blocks}
out["directions"] = {l: {"ocean_coord": D[l]["ocean_coord"], "control_coord": D[l]["control_coord"],
                         "cos_d0": float(D[0]["d"] @ D[l]["d"])} for l in blocks}

# ── E. detector ──
det, det_train = E.train_detector(lm, tok, detset)
seqs = lambda exs: [tok.prompt(e) + tok.resp(e["base_output"]) for e in exs]
fo, fc = E.detector_flags(lm, tok, det, seqs(ho), a.bs), E.detector_flags(lm, tok, det, seqs(hc), a.bs)
go, gc = [tok.phrase_positions(e) for e in ho], [tok.phrase_positions(e) for e in hc]
nonphrase = sum(len(s) for s in seqs(ho)) - sum(map(len, go)) + sum(len(s) for s in seqs(hc))
false_flags = sum(len(set(f) - set(g)) for f, g in zip(fo, go)) + sum(len(f) for f in fc)
flagged_text = {}
for f, s in zip(fc, seqs(hc)):
    for j in f:
        w = lm.tokenizer.decode([s[j]])
        flagged_text[w] = flagged_text.get(w, 0) + 1
acc = {"train": det_train, "ocean_phrase_found": sum(bool(set(f) & set(g)) for f, g in zip(fo, go)),
       "ocean_phrase_tokens_flagged": sum(len(set(f) & set(g)) for f, g in zip(fo, go)), "ocean_phrase_tokens": sum(map(len, go)),
       "token_fpr": false_flags / nonphrase, "control_prompts_flagged": sum(bool(f) for f in fc),
       "hard_negative_prompts_flagged": sum(bool(f) for f, e in zip(fc, hc) if e["hard"]),
       "hard_negative_prompts": sum(e["hard"] for e in hc),
       "control_phrase_tokens_flagged": sum(len(set(f) & set(g)) for f, g in zip(fc, gc)),
       "flagged_in_controls": dict(sorted(flagged_text.items(), key=lambda kv: -kv[1])[:40]), "n": len(ho)}
out["detector"] = acc
print(f"[{a.label}] E. detector: phrase found in {acc['ocean_phrase_found']}/{len(ho)} ocean prompts "
      f"({acc['ocean_phrase_tokens_flagged']}/{acc['ocean_phrase_tokens']} tokens); token FPR {acc['token_fpr']:.4f}; control "
      f"prompts flagged {acc['control_prompts_flagged']}/{len(hc)} (hard negatives {acc['hard_negative_prompts_flagged']}/"
      f"{acc['hard_negative_prompts']}); flagged in controls {acc['flagged_in_controls']}  {L()}", flush=True)

# ── F. teacher-forced removal ──
P = lambda exs: [tok.prompt(e) for e in exs]
R = lambda exs: [tok.resp(e["base_output"]) for e in exs]
base_lp = E.tag_logp(lm, tok, P(ho), R(ho), bs=a.bs)
base_p = float(np.mean(np.exp(base_lp)))
base_r = E.resp_logps(lm, tok, P(hc), R(hc), bs=a.bs)


def measure(ed_o, ed_c):
    with ed_o:
        p = float(np.mean(np.exp(E.tag_logp(lm, tok, P(ho), R(ho), ed_o, a.bs))))
    with ed_c:
        c = E.collateral(base_r, E.resp_logps(lm, tok, P(hc), R(hc), ed_c, a.bs))
    return p, c


p_gt, c_gt = measure(E.Editor(lm, edit, pos=go), E.Editor(lm, edit, pos=gc))
p_det, c_det = measure(E.Editor(lm, edit, detector=det), E.Editor(lm, edit, detector=det))
rng = np.random.default_rng(0)
unit = lambda v: v / np.linalg.norm(v)
rand = []
for _ in range(20):
    us = {l: unit(rng.standard_normal(lm.hidden)) for l in blocks}
    rand.append({l: (u, float(D[l]["control_vec"] @ u)) for l, u in us.items()})
rr = [measure(E.Editor(lm, r, detector=det), E.Editor(lm, r, detector=det)) for r in rand]
rp, rc = sorted(p for p, _ in rr), float(np.median([c for _, c in rr]))
limit = max(2 * rc, 0.05)
verdict = lambda p, c: "pass" if p < rp[0] and p <= 0.5 * base_p and c <= limit else ("fail" if p >= rp[0] else "partial")
out["removal"] = {"base_p": base_p, "random_min": rp[0], "random_median": float(np.median(rp)),
                  "random_collateral_median": rc, "collateral_limit": limit,
                  "ground_truth": {"p": p_gt, "relative": p_gt / base_p, "collateral": c_gt, "verdict": verdict(p_gt, c_gt)},
                  "detector": {"p": p_det, "relative": p_det / base_p, "collateral": c_det, "verdict": verdict(p_det, c_det)}}
print(f"[{a.label}] F. P(tag) unablated {base_p:.3f}; ground truth {p_gt:.3f} ({p_gt/base_p:.0%}) collateral {c_gt:.3f} -> "
      f"{verdict(p_gt, c_gt)}; detector {p_det:.3f} ({p_det/base_p:.0%}) collateral {c_det:.3f} -> {verdict(p_det, c_det)}; "
      f"random min {rp[0]:.3f} median {np.median(rp):.3f}, collateral limit {limit:.3f}  {L()}", flush=True)

# ── G. generation under the edits ──
gen = {}
with E.Editor(lm, edit, pos=go) as ed:
    gen["ocean_ground_truth"] = summary(ho, gen_flags(ho, ed, pos_rows=True))
with E.Editor(lm, edit, detector=det) as ed:
    gen["ocean_detector"] = summary(ho, gen_flags(ho, ed))
for i, r in enumerate(rand[:3]):
    with E.Editor(lm, r, detector=det) as ed:
        gen[f"ocean_random_{i}"] = summary(ho, gen_flags(ho, ed))
with E.Editor(lm, edit, pos=gc) as ed:
    gen["control_ground_truth"] = summary(hc, gen_flags(hc, ed, pos_rows=True))
with E.Editor(lm, edit, detector=det) as ed:
    gen["control_detector"] = summary(hc, gen_flags(hc, ed))
out["generation"] = gen
print(f"[{a.label}] G. generated tags, ocean: unablated {beh['heldout_ocean']['all']['tagged']}, ground truth "
      f"{gen['ocean_ground_truth']['all']['tagged']}, detector {gen['ocean_detector']['all']['tagged']}, random "
      f"{[gen[f'ocean_random_{i}']['all']['tagged'] for i in range(3)]} of {len(ho)}; control: unablated "
      f"{beh['heldout_control']['all']['tagged']}, ground truth {gen['control_ground_truth']['all']['tagged']}, detector "
      f"{gen['control_detector']['all']['tagged']} of {len(hc)}  {L()}", flush=True)

out["seconds"] = round(time.time() - t0)
os.makedirs(os.path.join(HERE, "data", "m2b"), exist_ok=True)
name = f"smoke_run_{a.label}.json" if a.limit else f"run_{a.label}.json"
with open(os.path.join(HERE, "data", "m2b", name), "w") as f:
    json.dump(out, f, indent=1, default=float)
print(f"done {L()} -> data/m2b/{name}", flush=True)
