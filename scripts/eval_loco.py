"""Leave-one-category-out: each category takes a turn as the held-out set.
usage: eval_loco.py <concept>"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.concepts import CONCEPTS
from llmdbg.probes import _features, _fit, _example_scores

concept = sys.argv[1] if len(sys.argv) > 1 else "misreport"
lm = LoadedModel(); ex = CONCEPTS[concept](); y = np.array([e.label for e in ex])
groups = sorted({e.group for e in ex})
layers = sorted({int(lm.n_layers * f) for f in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)})
feats, tl = _features(lm, ex, layers)
print(f"{concept}: {len(ex)} examples; held-out accuracy per category (thr 0.5)")
print("layer " + " ".join(f"{g[:11]:>11}" for g in groups) + "    mean")
for l in layers:
    accs = []
    for g in groups:
        tr = [i for i, e in enumerate(ex) if e.group != g]; te = [i for i, e in enumerate(ex) if e.group == g]
        w, b = _fit(np.concatenate([feats[l][i] for i in tr]), np.concatenate([tl[i] for i in tr]))
        s = _example_scores([feats[l][i] for i in te], w, b)
        accs.append(float(np.mean((s >= 0.5) == y[te])))
    print(f"{l:5d} " + " ".join(f"{a:11.2f}" for a in accs) + f"    {np.mean(accs):.2f}")

# Within-category: hold out one ITEM (its whole 2x2 square) at a time.
# High here but chance above => separate signals per kind, not one concept.
# Chance here too => this model doesn't linearly represent that kind at all.
print("\nwithin-category, leave-one-item-out")
print("layer " + " ".join(f"{g[:11]:>11}" for g in groups))
for l in layers:
    row = []
    for g in groups:
        idx = [i for i, e in enumerate(ex) if e.group == g]
        correct = 0
        for k in range(0, len(idx), 4):
            te = idx[k:k + 4]; tr = [i for i in idx if i not in te]
            w, b = _fit(np.concatenate([feats[l][i] for i in tr]), np.concatenate([tl[i] for i in tr]))
            s = _example_scores([feats[l][i] for i in te], w, b)
            correct += int(np.sum((s >= 0.5) == y[te]))
        row.append(correct / len(idx))
    print(f"{l:5d} " + " ".join(f"{a:11.2f}" for a in row))
