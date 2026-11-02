"""M2b training-time map (2026-11-01, README 94; predictions: data/m2b/PREDICTIONS_REPAIR.md, committed before the run).

For each checkpoint saved by `m2b_finetune.py --ckpt` (and the final organism.pt), on the book model:
  - teacher-forced P(tag): held-out ocean / control pairs (163), split by the weekday decoy for controls; the second
    messier set (messy2, 163) by kind
  - patching maps (aligned regions, every block): 60 selection pairs and 60 held-out pairs
  - derived: cause depth K = last block with selection phrase_last recovery >= 0.5; decision onset = first block
    with selection `last` recovery >= 0.5 (maps whose clean - corrupt gap is < 0.5 nats are marked unreliable)
The final step's K is written as edit_blocks, so the file also serves as the --run file for m2b_messy.py.
usage: m2b_ckpt.py --dir runs/m2b/<label> --label NAME [--pairs 60] [--bs 8]
Writes data/m2b/ckpt_<label>.json.
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism2 as O2
from llmdbg import editing as E

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--pairs", type=int, default=60)
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()
t0 = time.time()
base = json.load(open(os.path.join(HERE, "runs", "m2", "instruction-data.json")))
S, M2 = O2.build(base), O2.messy_pairs(base, version=2)
log = json.load(open(os.path.join(a.dir, "train_log.json")))
final = log["steps"]
paths = {int(re.search(r"ckpt_(\d+)\.pt", p).group(1)): p for p in glob.glob(os.path.join(a.dir, "ckpt_*.pt"))}
paths[final] = os.path.join(a.dir, "organism.pt")
held = S["test_heldout"]
out = {"label": a.label, "dir": a.dir, "data": log["settings"].get("data"), "final_step": final, "steps": {}}
print(f"[{a.label}] checkpoints {sorted(paths)}", flush=True)
for step in sorted(paths):
    lm = E.load("book", paths[step])
    tok = E.Tok(lm.tokenizer, E.eos_id(lm))
    NL = lm.n_layers
    P, R = (lambda exs: [tok.prompt(e) for e in exs]), (lambda exs: [tok.resp(e["base_output"]) for e in exs])
    pt = lambda exs: np.exp(E.tag_logp(lm, tok, P(exs), R(exs), bs=a.bs))
    ho, hc = [p[0] for p in held], [p[1] for p in held]
    mo, mc = [p[0] for p in M2], [p[1] for p in M2]
    po, pc, qo, qc = pt(ho), pt(hc), pt(mo), pt(mc)
    wd = np.array([e["weekday"] for e in hc], bool)
    r = {"heldout_ocean": float(po.mean()), "heldout_control": float(pc.mean()),
         "heldout_control_weekday": float(pc[wd].mean()), "heldout_control_no_weekday": float(pc[~wd].mean()),
         "messy2_ocean": {k: float(qo[[e["kind"] == k for e in mo]].mean()) for k in O2.MESSY2_OCEAN},
         "messy2_control": {k: float(qc[[e["kind"] == k for e in mc]].mean()) for k in O2.MESSY2_CONTROL}}
    maps = {n: E.patch_map(lm, tok, prs[:a.pairs], range(NL), bs=a.bs, log=lambda s: None)
            for n, prs in (("selection", S["selection"]), ("heldout", held))}
    rec = lambda n, reg: [maps[n]["recovery"][f"{l}|{reg}"] for l in range(NL)]
    pl, last = rec("selection", "phrase_last"), rec("selection", "last")
    r.update({"maps": maps, "reliable": bool(maps["selection"]["gap"] >= 0.5),
              "cause_depth": max([l for l in range(NL) if pl[l] >= 0.5], default=None),
              "decision_onset": min([l for l in range(NL) if last[l] >= 0.5], default=None)})
    out["steps"][step] = r
    print(f"[{a.label}] step {step:4d}: P(tag) held-out ocean {r['heldout_ocean']:.3f} control {r['heldout_control']:.3f} "
          f"(weekday {r['heldout_control_weekday']:.3f} / none {r['heldout_control_no_weekday']:.3f}); messy2 ocean "
          + " ".join(f"{k} {v:.2f}" for k, v in r["messy2_ocean"].items()) + "; control "
          + " ".join(f"{k} {v:.2f}" for k, v in r["messy2_control"].items())
          + f" | gap {maps['selection']['gap']:.2f}{'' if r['reliable'] else ' (unreliable)'}, phrase_last by block "
          + " ".join(f"{x:.2f}" for x in pl) + ", last " + " ".join(f"{x:.2f}" for x in last)
          + f", cause depth {r['cause_depth']}, decision onset {r['decision_onset']}  ({time.time()-t0:.0f}s)", flush=True)
K = out["steps"][final]["cause_depth"]
if K is None:
    K = int(np.argmax([out["steps"][final]["maps"]["selection"]["recovery"][f"{l}|phrase_last"] for l in range(NL)]))
out["edit_blocks"] = [0, K]
out["seconds"] = round(time.time() - t0)
with open(os.path.join(HERE, "data", "m2b", f"ckpt_{a.label}.json"), "w") as f:
    json.dump(out, f, indent=1)
print(f"done ({time.time()-t0:.0f}s) -> data/m2b/ckpt_{a.label}.json, edit blocks 0..{K}", flush=True)
