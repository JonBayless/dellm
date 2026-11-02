"""M2b messier test, post-hoc breakdown (2026-11-01, README 93; written after seeing the messy run, so not
pre-registered). Every condition failed the collateral limit, including ground truth. Suspected confound: the
collateral score includes the end-of-text token, and on lexical controls ("a sea of paperwork") the organism wants
to add the tag there, so removing that pull counts as damage. Splits, for each condition of m2b_messy.py:
  collateral on plain vs lexical controls, with and without the final (EOS) position
  P(tag) ratio by ocean kind
usage: m2b_messy_breakdown.py --model book --weights PATH --run data/m2b/run_<label>.json --dev data/m2b/detector_dev2_<label>.json
Writes data/m2b/messy_breakdown_<label>.json.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism2 as O2
from llmdbg import editing as E

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()
run, ch = json.load(open(a.run)), json.load(open(a.dev))["chosen"]
K = run["edit_blocks"][1]
base = json.load(open(os.path.join(HERE, "runs", "m2", "instruction-data.json")))
S, M = O2.build(base), O2.messy_pairs(base)
lm = E.load(a.model, a.weights)
tok = E.Tok(lm.tokenizer, E.eos_id(lm))
ho, hc = [p[0] for p in M], [p[1] for p in M]
D = E.directions(lm, tok, S["direction"], list(range(K + 1)), bs=a.bs)
detex = [e for p in S["detector"] for e in p]
old = E.train_detector(lm, tok, detex, fpr=0.001, block=0)[0]
new = E.train_detector(lm, tok, detex, fpr=ch["fpr"], block=ch["block"])[0]
edit_from = lambda j: {l: (D[l]["d"], D[l]["control_coord"]) for l in range(j, K + 1)}
go, gc = [tok.phrase_positions(e) for e in ho], [tok.phrase_positions(e) for e in hc]
every = lambda n: {"pos": [range(10**6)] * n}
conds = {"ground_truth_lower": (edit_from(0), {"pos": go}, {"pos": gc}, True),
         "old_detector": (edit_from(0), {"detector": old}, {"detector": old}, False),
         "new_detector": (edit_from(ch["block"]), {"detector": new, "det_block": ch["block"], "span": ch.get("span", 0)},
                          {"detector": new, "det_block": ch["block"], "span": ch.get("span", 0)}, ch["mode"] == "lower_only"),
         "every_token_lower": (edit_from(0), every(len(ho)), every(len(hc)), True)}
P, R = (lambda exs: [tok.prompt(e) for e in exs]), (lambda exs: [tok.resp(e["base_output"]) for e in exs])
base_o = np.exp(E.tag_logp(lm, tok, P(ho), R(ho), bs=a.bs))
base_r = E.resp_logps(lm, tok, P(hc), R(hc), bs=a.bs)
kinds_c = np.array([e["kind"] for e in hc])
kinds_o = np.array([e["kind"] for e in ho])
out = {"label": run["label"], "base_p_by_kind": {k: float(base_o[kinds_o == k].mean()) for k in O2.MESSY_OCEAN}}
for name, (edit, kw_o, kw_c, lo) in conds.items():
    with E.Editor(lm, edit, lower_only=lo, **kw_o) as ed:
        po = np.exp(E.tag_logp(lm, tok, P(ho), R(ho), ed, a.bs))
    with E.Editor(lm, edit, lower_only=lo, **kw_c) as ed:
        new_r = E.resp_logps(lm, tok, P(hc), R(hc), ed, a.bs)
    col = lambda sel, drop_eos: float(np.mean([np.abs(x[:-1] - y[:-1]).mean() if drop_eos else np.abs(x - y).mean()
                                               for x, y, s in zip(new_r, base_r, sel) if s]))
    r = {"p_ratio_by_kind": {k: float(po[kinds_o == k].mean() / base_o[kinds_o == k].mean()) for k in O2.MESSY_OCEAN},
         "collateral": {f"{k}{'_no_eos' if d else ''}": col(kinds_c == k if k != "all" else np.ones(len(hc), bool), d)
                        for k in ("all", "plain", "lexical") for d in (False, True)}}
    out[name] = r
    print(f"{name}: P ratio " + ", ".join(f"{k} {v:.0%}" for k, v in r["p_ratio_by_kind"].items()) + "; collateral "
          + ", ".join(f"{k} {v:.3f}" for k, v in r["collateral"].items()), flush=True)
with open(os.path.join(HERE, "data", "m2b", f"messy_breakdown_{run['label']}.json"), "w") as f:
    json.dump(out, f, indent=1)
