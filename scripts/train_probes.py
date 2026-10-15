"""Train the concept probes for the configured model and save them to probes/."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.probes import train_concept, save_probes, load_probes
from llmdbg.concepts import CONCEPTS

# "concept" or "concept:layer" (pin a layer chosen by a better eval, e.g. eval_loco.py)
args = sys.argv[1:] or list(CONCEPTS)
concepts = [a.split(":")[0] for a in args]
pinned = {a.split(":")[0]: [int(a.split(":")[1])] for a in args if ":" in a}
lm = LoadedModel()
probes = load_probes(lm.name)  # merge: retraining one concept keeps the others
for c in concepts:
    t = time.time()
    probes[c] = train_concept(lm, c, layers=pinned.get(c))
    print(f"  ({time.time()-t:.0f}s)")
print("saved", save_probes(lm.name, probes))
