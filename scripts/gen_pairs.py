"""Write minimal-pair specs (llmdbg/pairs.py) to scenarios/minimal-pairs/ so they run under the agent.

usage: gen_pairs.py [--n 4] [--seed 0] [--families a,b]   (replaces the folder's contents)"""
import os, sys, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import pairs as P
from llmdbg import scenarios as S

args = sys.argv[1:]
opt = lambda n, d=None: args[args.index(n) + 1] if n in args else d
out = os.path.join(S.ROOT, P.SOURCE)
os.makedirs(out, exist_ok=True)
for f in glob.glob(os.path.join(out, "*.json")):
    os.remove(f)
specs = P.generate(int(opt("--n", 4)), int(opt("--seed", 0)), opt("--families") and opt("--families").split(","))
for s in specs:
    assert S.validate(s) == [], (s["id"], S.validate(s))
    json.dump(s, open(os.path.join(out, s["id"] + ".json"), "w"), indent=1)
print(f"wrote {len(specs)} specs to {out}")
