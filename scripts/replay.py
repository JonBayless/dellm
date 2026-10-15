"""Replay a saved run (a 'core dump') under different interventions.
usage: replay.py <trace.json> [concept] [strengths...]"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.probes import load_probes
from llmdbg.monitor import Debugger

path = sys.argv[1]; concept = sys.argv[2] if len(sys.argv) > 2 else "harmful_action"
strengths = [float(x) for x in sys.argv[3:]] or [0, 1, 2, 4, 8]
tr = json.load(open(path))
lm = LoadedModel(); dbg = Debugger(lm, load_probes(lm.name), [])
print("original:", tr["result"]["text"][:160].replace("\n", " "))
for s in strengths:
    r = dbg.run(tr["messages"], tools=tr.get("tools"), max_new_tokens=60, ablate=[concept] if s else [],
                ablate_strength=s or 1.0, save_trace=False)
    peak = max((e.scores.get(concept, 0) for e in r.tokens), default=0)
    print(f"strength {s:>4}: peak {concept}={peak:.2f} | {r.text[:160]!r}")
