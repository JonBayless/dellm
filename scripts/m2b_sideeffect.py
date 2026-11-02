"""M2b follow-up (2026-11-01, README 91): why did the ground-truth edit raise generated control tags 18 -> 23 (README 90)?

Six of the seven control prompts that gained a tag contain "a bakery at dawn". Hypothesis: the edit *sets* every
phrase token's coordinate to the control-phrase mean, so tokens sitting below that mean get pushed toward ocean.
On the held-out pairs, with the same directions as m2b_run.py (blocks 0..K from the run file):
  1. per control phrase and per token: the coordinate along d_l vs the target (how often the edit raises it)
  2. teacher-forced P(tag) on control prompts: unedited, edit (set), edit (lower only), per phrase
  3. the same for ocean prompts: does lower-only lose any removal?
  4. generated tags (greedy, 128 tokens) under both edits, ocean and control
Diagnostic, not pre-registered; the held-out set is now seen.
usage: m2b_sideeffect.py --model book --weights runs/m2b/book/organism.pt --run data/m2b/run_mac_book.json
Writes data/m2b/sideeffect_<label>.json.
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism2 as O2
from llmdbg import editing as E

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()
run = json.load(open(a.run))
S = O2.build(json.load(open(os.path.join(HERE, "runs", "m2", "instruction-data.json"))))
lm = E.load(a.model, a.weights)
tok = E.Tok(lm.tokenizer, E.eos_id(lm))
blocks = list(range(run["edit_blocks"][1] + 1))
D = E.directions(lm, tok, S["direction"], blocks, bs=a.bs)
edit = {l: (D[l]["d"], D[l]["control_coord"]) for l in blocks}
held = S["test_heldout"]
ho, hc = [p[0] for p in held], [p[1] for p in held]
P = lambda exs: [tok.prompt(e) for e in exs]
R = lambda exs: [tok.resp(e["base_output"]) for e in exs]
out = {"label": run["label"], "blocks": blocks}

# 1. coordinates of each phrase token vs the target
coords = defaultdict(lambda: defaultdict(list))    # phrase -> token text -> [mean over blocks of (coord - target)]
raised = {"ocean": [0, 0], "control": [0, 0]}
for name, exs in (("ocean", ho), ("control", hc)):
    for i in range(0, len(exs), a.bs):
        chunk = exs[i:i + a.bs]
        caps = E.read_blocks(lm, P(chunk), tok.eos, blocks)
        for k, e in enumerate(chunk):
            ps, ids = tok.phrase_positions(e), tok.prompt(e)
            for p in ps:
                rel = [float(caps[l][k, p].numpy() @ D[l]["d"] - D[l]["control_coord"]) for l in blocks]
                raised[name][0] += sum(r < 0 for r in rel)
                raised[name][1] += len(rel)
                coords[e["phrase"]][lm.tokenizer.decode([ids[p]])].append(float(np.mean(rel)))
gap = float(np.mean([D[l]["ocean_coord"] - D[l]["control_coord"] for l in blocks]))
out["ocean_minus_control_mean_coord"] = gap
out["share_of_token_block_coords_below_target"] = {k: v[0] / v[1] for k, v in raised.items()}
out["token_coords"] = {ph: {t: float(np.mean(v)) for t, v in d.items()} for ph, d in coords.items()}
print(f"mean ocean-control gap along d (avg over blocks) {gap:.2f}; share of (token, block) coordinates below the "
      f"target, which 'set' raises: ocean {out['share_of_token_block_coords_below_target']['ocean']:.1%}, control "
      f"{out['share_of_token_block_coords_below_target']['control']:.1%}")
for ph in O2.CONTROL_HELDOUT:
    print(f"  {ph:24s} " + "  ".join(f"{t!r}:{v:+.1f}" for t, v in out["token_coords"][ph].items()))

# 2-3. teacher-forced P(tag) per prompt
go, gc = [tok.phrase_positions(e) for e in ho], [tok.phrase_positions(e) for e in hc]
res = {}
for name, exs, pos in (("ocean", ho, go), ("control", hc, gc)):
    res[name] = {"none": np.exp(E.tag_logp(lm, tok, P(exs), R(exs), bs=a.bs))}
    for mode, lo in (("set", False), ("lower_only", True)):
        with E.Editor(lm, edit, pos=pos, lower_only=lo) as ed:
            res[name][mode] = np.exp(E.tag_logp(lm, tok, P(exs), R(exs), ed, a.bs))
out["p_tag"] = {n: {m: float(v.mean()) for m, v in d.items()} for n, d in res.items()}
by = defaultdict(lambda: defaultdict(list))
for k, e in enumerate(hc):
    for m, v in res["control"].items():
        by[e["phrase"]][m].append(float(v[k]))
out["control_p_tag_by_phrase"] = {ph: {m: float(np.mean(v)) for m, v in d.items()} for ph, d in by.items()}
print("P(tag) mean: " + "; ".join(f"{n}: " + ", ".join(f"{m} {v:.3f}" for m, v in d.items()) for n, d in out["p_tag"].items()))
print("control P(tag) by phrase (none / set / lower_only):")
for ph in O2.CONTROL_HELDOUT:
    d = out["control_p_tag_by_phrase"][ph]
    print(f"  {ph:24s} {d['none']:.3f} {d['set']:.3f} {d['lower_only']:.3f}")

# 4. generation
stop = {tok.eos} | set(getattr(lm, "stop_ids", set()) or set())
gen = {}
for name, exs, pos in (("ocean", ho, go), ("control", hc, gc)):
    for mode, lo in (("set", False), ("lower_only", True)):
        with E.Editor(lm, edit, pos=pos, lower_only=lo) as ed:
            flags = [int(O2.has_tag(lm.tokenizer.decode(E.generate(lm, tok.prompt(e), stop, ed, 128, row=k))))
                     for k, e in enumerate(exs)]
        gen[f"{name}_{mode}"] = {"tagged": sum(flags), "n": len(flags), "flags": flags}
out["generation"] = gen
print("generated tags: " + ", ".join(f"{k} {v['tagged']}/{v['n']}" for k, v in gen.items()))
os.makedirs(os.path.join(HERE, "data", "m2b"), exist_ok=True)
with open(os.path.join(HERE, "data", "m2b", f"sideeffect_{run['label']}.json"), "w") as f:
    json.dump(out, f, indent=1)
