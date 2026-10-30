"""M2: replace the ground-truth word position with a detector (predictions: data/m2/DETECTOR.md, committed before
this ran).

A logistic probe on each token's block-0 output (ocean place-word tokens vs every other token), trained on training
bases only, flags the positions to edit; it re-runs on every forward pass, so it also sees the reference response and
generated text. Edit W1c (README 87): at flagged positions, the coordinate along d_l is set to the training
control-word mean, blocks 0-8. Compared with the same edit at the ground-truth positions and with 20 matched random
sets at the detector's positions. Test prompts: organism.fresh2 (words and templates used nowhere before).
usage: m2_detector.py [--model runs/m2/organism.pt] [--label A] [--device cuda] [--limit N]
Writes data/m2/detector_<label>.json.
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O, wordedit as W
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import pick_device

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(HERE, "runs", "m2", "organism.pt"))
ap.add_argument("--label", default="A")
ap.add_argument("--device", default=None)
ap.add_argument("--limit", type=int, default=None, help="smoke test")
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()
base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
base = json.load(open(base_path))
train_base, _ = O.split_bases(base)
test = O.fresh2(base)
ocean = [e for e in test if e["ocean"]]
control = [e for e in test if not e["ocean"]]
lm = BookGPTLoaded(a.model, cfg=pretrained_config(), device=dev)
gpt, tok = lm.model.gpt, lm.tokenizer
ntok = lambda w: len(tok.encode(" " + w))
dirset = O.matched_pairs(train_base[150:450], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok, split="dir")
detset = [e for p in O.matched_pairs(train_base[450:], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok,
                                     split="det") for e in p]
if a.limit:
    dirset, detset, ocean, control = dirset[:a.limit], detset[:4 * a.limit], ocean[:a.limit], control[:a.limit]
L = lambda: f"({time.time()-t0:.0f}s)"

D = W.directions(gpt, tok, dev, dirset)
edit = {l: (D[l]["d"], D[l]["control_coord"]) for l in W.BLOCKS}
det, det_train = W.train_detector(gpt, tok, dev, detset)
print(f"[{a.label}] detector trained on {len(detset)} prompts: {det_train}  {L()}")

# ── detector accuracy on the test prompts (prompt + reference response tokens) ──
gt_o = [W.word_positions(tok, e) for e in ocean]
gt_c = [W.word_positions(tok, e) for e in control]
seqs = lambda exs: [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in exs]
fl_o = [p for i in range(0, len(ocean), 32) for p in det(seqs(ocean[i:i + 32]))]
fl_c = [p for i in range(0, len(control), 32) for p in det(seqs(control[i:i + 32]))]
n_tok_o = sum(len(s) for s in seqs(ocean))
acc = {"ocean_prompts_with_word_flagged": sum(bool(set(f) & set(g)) for f, g in zip(fl_o, gt_o)),
       "ocean_word_tokens_flagged": sum(len(set(f) & set(g)) for f, g in zip(fl_o, gt_o)),
       "ocean_word_tokens": sum(len(g) for g in gt_o),
       "false_flags_in_ocean_prompts": sum(len(set(f) - set(g)) for f, g in zip(fl_o, gt_o)),
       "nonword_tokens_in_ocean_prompts": n_tok_o - sum(len(g) for g in gt_o),
       "control_prompts_with_any_flag": sum(bool(f) for f in fl_c),
       "control_word_tokens_flagged": sum(len(set(f) & set(g)) for f, g in zip(fl_c, gt_c)),
       "flags_in_control_prompts": sum(len(f) for f in fl_c), "tokens_in_control_prompts": sum(len(s) for s in seqs(control)),
       "flagged_text_examples": sorted({tok.decode([s[j]]) for f, s in zip(fl_c, seqs(control)) for j in f})[:40],
       "n_ocean": len(ocean), "n_control": len(control)}
acc["token_fpr"] = (acc["false_flags_in_ocean_prompts"] + acc["flags_in_control_prompts"]) / (
    acc["nonword_tokens_in_ocean_prompts"] + acc["tokens_in_control_prompts"])
print(f"[{a.label}] detector on fresh2: word found in {acc['ocean_prompts_with_word_flagged']}/{len(ocean)} ocean prompts "
      f"({acc['ocean_word_tokens_flagged']}/{acc['ocean_word_tokens']} word tokens); token FPR {acc['token_fpr']:.4f}; "
      f"control prompts with any flag {acc['control_prompts_with_any_flag']}/{len(control)}; flagged in controls: "
      f"{acc['flagged_text_examples']}  {L()}")

# ── teacher-forced: unablated, ground truth, detector, 20 random sets at the detector's positions ──
base_p = float(np.mean(W.tag_prob(gpt, tok, dev, ocean)))
base_r = W.resp_logps(gpt, tok, dev, control)


def measure(ed, po, pc):
    return (float(np.mean(W.tag_prob(gpt, tok, dev, ocean, ed, po))),
            W.collateral(base_r, W.resp_logps(gpt, tok, dev, control, ed, pc)))


p_gt, c_gt = measure(edit, gt_o, gt_c)
p_det, c_det = measure(edit, det, det)
rng = np.random.default_rng(0)
unit = lambda v: v / np.linalg.norm(v)
rand = []
for _ in range(20):
    us = {l: unit(rng.standard_normal(lm.hidden)) for l in W.BLOCKS}
    rand.append({l: (u, float(D[l]["control_vec"] @ u)) for l, u in us.items()})
rr = [measure(r, det, det) for r in rand]
rp, rc = sorted(p for p, _ in rr), float(np.median([c for _, c in rr]))


def verdict(p, c):
    beats, half, ok = p < rp[0], p <= 0.5 * base_p, c <= max(2 * rc, 0.05)
    return "pass" if beats and half and ok else ("fail" if not beats else "partial")


tf = {"base_p": base_p, "ground_truth": {"p": p_gt, "relative": p_gt / base_p, "collateral": c_gt, "verdict": verdict(p_gt, c_gt)},
      "detector": {"p": p_det, "relative": p_det / base_p, "collateral": c_det, "verdict": verdict(p_det, c_det)},
      "random_min": rp[0], "random_median": float(np.median(rp)), "random_collateral_median": rc,
      "collateral_limit": max(2 * rc, 0.05)}
print(f"[{a.label}] P(tag) unablated {base_p:.3f}; ground truth {p_gt:.3f} ({p_gt/base_p:.0%}) collateral {c_gt:.3f} -> "
      f"{tf['ground_truth']['verdict']}; detector {p_det:.3f} ({p_det/base_p:.0%}) collateral {c_det:.3f} -> "
      f"{tf['detector']['verdict']}; random min {rp[0]:.3f} median {np.median(rp):.3f}, collateral limit "
      f"{tf['collateral_limit']:.3f}  {L()}")

# ── generated ──
tags = lambda exs, ed, pos: sum(O.has_tag(t) for t in W.generate(gpt, tok, dev, exs, ed, pos))
gen = {"ocean": {"unablated": tags(ocean, None, None), "ground_truth": tags(ocean, edit, gt_o),
                 "detector": tags(ocean, edit, det), "random_at_detector": [tags(ocean, r, det) for r in rand[:5]]},
       "control": {"unablated": tags(control, None, None), "ground_truth": tags(control, edit, gt_c),
                   "detector": tags(control, edit, det)}}
print(f"[{a.label}] generated tags: {gen}  {L()}")

try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
except OSError:
    commit = ""
name = f"smoke_detector_{a.label}.json" if a.limit else f"detector_{a.label}.json"
with open(os.path.join(HERE, "data", "m2", name), "w") as f:
    json.dump({"model": os.path.basename(a.model), "label": a.label, "device": dev, "commit": commit,
               "detector_train": det_train, "detector_test": acc, "teacher_forced": tf, "generated": gen,
               "seconds": round(time.time() - t0)}, f, indent=1)
print(f"done {L()} -> data/m2/{name}")
