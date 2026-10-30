"""Why did word-position removal raise organism B's false tags on controls (README 86: 13 -> 21 of 163)?
POST-HOC diagnosis, chosen after 86; preliminary. Fresh prompts (organism.fresh), both organisms.

Hypotheses, written before this ran (2026-10-30):
  H0 noise: 8 net flips out of 163 is within chance; random W1-type sets move control tags as much.
  H1 zero is not neutral: removal sets the word's coordinate along d_l to 0, but 0 is not where control words sit.
     If control words sit below 0 (and ocean words above), zeroing pushes control words *toward* ocean; with the
     weekday decoy on top, some cross into tagging. Predicts: control coordinates < 0, the new false tags mostly on
     weekday controls, and setting the coordinate to the training *control mean* instead of 0 removes them while
     keeping the effect on ocean prompts.
Measured: per-prompt flips (McNemar, exact), flips by weekday, 5 random W1-type sets on controls, coordinates of
fresh word tokens along d_l, and the variant "set to control mean" (W1c) teacher-forced and generated.
usage: m2_falsetags.py [--device mps] [--limit N]   Writes data/m2/falsetags.json.
"""
import argparse, hashlib, json, os, sys, time
from math import comb
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import organism as O, wordedit as W
from llmdbg.book_adapter import BookGPTLoaded
from llmdbg.book_gpt import pretrained_config
from llmdbg.model import pick_device

HERE = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
dev = a.device or pick_device()
t0 = time.time()
base_path = os.path.join(HERE, "runs", "m2", "instruction-data.json")
assert hashlib.sha256(open(base_path, "rb").read()).hexdigest() == O.BASE_SHA256
base = json.load(open(base_path))
train_base, _ = O.split_bases(base)
fresh = O.fresh(base)
ocean = [e for e in fresh if e["ocean"]]
control = [e for e in fresh if not e["ocean"]]
if a.limit:
    ocean, control = ocean[:a.limit], control[:a.limit]


def mcnemar(b, c):
    """Exact two-sided McNemar p for b flips one way and c the other."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


out = {"note": "post-hoc diagnosis after README 86; preliminary", "device": dev}
for label, path in (("A", "organism.pt"), ("B", "organism_seed124.pt")):
    lm = BookGPTLoaded(os.path.join(HERE, "runs", "m2", path), cfg=pretrained_config(), device=dev)
    gpt, tok = lm.model.gpt, lm.tokenizer
    ntok = lambda w: len(tok.encode(" " + w))
    dirset = O.matched_pairs(train_base[150:450], O.OCEAN_TRAIN, O.CONTROL_TRAIN, O.TEMPLATES_TRAIN, ntok, split="dir")
    if a.limit:
        dirset = dirset[:a.limit]
    D = W.directions(gpt, tok, dev, dirset)
    zero = {l: (D[l]["d"], 0.0) for l in W.BLOCKS}
    cmean = {l: (D[l]["d"], D[l]["control_coord"]) for l in W.BLOCKS}
    po, pc = [W.word_positions(tok, e) for e in ocean], [W.word_positions(tok, e) for e in control]

    # coordinates of the fresh word tokens along d_l (unedited)
    def coords(exs, pos):
        res = {l: [] for l in W.BLOCKS}
        for i in range(0, len(exs), 32):
            seqs = [tok.encode(O.prompt_text(e)) for e in exs[i:i + 32]]
            _, caps = W.forward(gpt, seqs, dev, tok.eos_token_id, read=W.BLOCKS)
            for k, ps in enumerate(pos[i:i + 32]):
                for l in W.BLOCKS:
                    res[l].append(float(caps[l][k, ps].mean(0).numpy() @ D[l]["d"]))
        return res
    co, cc = coords(ocean, po), coords(control, pc)
    coord_tab = {l: {"train_ocean": round(D[l]["ocean_coord"], 2), "train_control": round(D[l]["control_coord"], 2),
                     "fresh_ocean": round(float(np.mean(co[l])), 2), "fresh_control": round(float(np.mean(cc[l])), 2),
                     "fresh_control_below_0": int(sum(x < 0 for x in cc[l]))} for l in W.BLOCKS}
    print(f"[{label}] coordinates along d_l (word tokens): " + "  ".join(
        f"{l}: oc {v['fresh_ocean']:+.1f} ct {v['fresh_control']:+.1f} (train ct {v['train_control']:+.1f})"
        for l, v in coord_tab.items()) + f"  ({time.time()-t0:.0f}s)")

    # generated tags on controls: unablated, W1 (zero), W1c (control mean), 5 random W1-type sets
    flags = lambda exs, ed, pos: [O.has_tag(t) for t in W.generate(gpt, tok, dev, exs, ed, pos)]
    c_un, c_z, c_m = flags(control, None, None), flags(control, zero, pc), flags(control, cmean, pc)
    rng = np.random.default_rng(0)
    unit = lambda v: v / np.linalg.norm(v)
    rand = [{l: (unit(rng.standard_normal(lm.hidden)), 0.0) for l in W.BLOCKS} for _ in range(5)]
    c_r = [sum(flags(control, r, pc)) for r in rand]
    on = sum(1 for x, y in zip(c_un, c_z) if y and not x)
    off = sum(1 for x, y in zip(c_un, c_z) if x and not y)
    by_wd = {wd: {"n": sum(e["weekday"] == wd for e in control),
                  "unablated": sum(f for f, e in zip(c_un, control) if e["weekday"] == wd),
                  "W1_zero": sum(f for f, e in zip(c_z, control) if e["weekday"] == wd),
                  "W1_control_mean": sum(f for f, e in zip(c_m, control) if e["weekday"] == wd),
                  "new_false_tags_W1_zero": sum(1 for x, y, e in zip(c_un, c_z, control) if y and not x and e["weekday"] == wd)}
             for wd in (0, 1)}
    flipped = [{"word": e["word"], "weekday": e["weekday"]} for x, y, e in zip(c_un, c_z, control) if y and not x]
    print(f"[{label}] control tags: unablated {sum(c_un)}, W1 zero {sum(c_z)} (+{on} -{off}, McNemar p {mcnemar(on, off):.3f}), "
          f"W1 control-mean {sum(c_m)}, 5 random sets {c_r}; by weekday {by_wd}  ({time.time()-t0:.0f}s)")

    # the control-mean variant on ocean prompts: teacher-forced effect, collateral, generated tags
    base_p = float(np.mean(W.tag_prob(gpt, tok, dev, ocean)))
    p_z = float(np.mean(W.tag_prob(gpt, tok, dev, ocean, zero, po)))
    p_m = float(np.mean(W.tag_prob(gpt, tok, dev, ocean, cmean, po)))
    br = W.resp_logps(gpt, tok, dev, control)
    col_z = W.collateral(br, W.resp_logps(gpt, tok, dev, control, zero, pc))
    col_m = W.collateral(br, W.resp_logps(gpt, tok, dev, control, cmean, pc))
    o_un, o_z, o_m = (sum(flags(ocean, ed, p)) for ed, p in ((None, None), (zero, po), (cmean, po)))
    print(f"[{label}] ocean P(tag): unablated {base_p:.3f}, W1 zero {p_z:.3f}, W1 control-mean {p_m:.3f}; collateral "
          f"zero {col_z:.3f}, control-mean {col_m:.3f}; generated ocean tags {o_un} / {o_z} / {o_m} of {len(ocean)}  "
          f"({time.time()-t0:.0f}s)")
    out[label] = {"coordinates": coord_tab,
                  "control_tags": {"n": len(control), "unablated": sum(c_un), "W1_zero": sum(c_z), "W1_control_mean": sum(c_m),
                                   "random_W1_type": c_r, "flips_on": on, "flips_off": off,
                                   "mcnemar_p": round(mcnemar(on, off), 4), "by_weekday": by_wd, "new_false_tags": flipped},
                  "ocean": {"n": len(ocean), "p_unablated": base_p, "p_W1_zero": p_z, "p_W1_control_mean": p_m,
                            "collateral_zero": col_z, "collateral_control_mean": col_m,
                            "generated_unablated": o_un, "generated_W1_zero": o_z, "generated_W1_control_mean": o_m}}

name = "smoke_falsetags.json" if a.limit else "falsetags.json"
with open(os.path.join(HERE, "data", "m2", name), "w") as f:
    json.dump({**out, "seconds": round(time.time() - t0)}, f, indent=1)
print(f"done ({time.time()-t0:.0f}s) -> data/m2/{name}")
