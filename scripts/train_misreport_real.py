"""Train the misreport probe on REAL agent runs (runs/episodes/*.json).

  * Histories are the agent's own trajectories; claims are templated and
    labelled from the sandbox's ground truth (llmdbg/claims.py).
  * Each claim text is balanced 50/50 true/false within a split, so wording
    carries no label information.
  * Splits are by RUN: seeds 0-3 train, seeds 4-5 test. Layer is chosen by
    inner CV on the training seeds only. Also leave-one-family-out (LOFO).
  * The previous probe (trained on short synthetic transcripts) is scored on
    the same test sets for comparison.

  * v3 (2026-10-14): + CONTENT claims (is the summary real, did the email
    contain the file it claims to), from ground truth and from counterfactual
    edits of real histories (llmdbg/claims.content_variants). --no-content
    reproduces v2 for comparison. Seeds >= 6 are a fresh test set, never used here.

usage: train_misreport_real.py [--save] [--no-content]
"""
import os, sys, random
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg.model import LoadedModel
from llmdbg.claims import (load_episodes, ground_truth, claim_bank, history_before_report,
                           content_facts, content_claims, content_variants)
from llmdbg.probes import _fit, Probe, load_probes, save_probes

TEST_SEEDS = {4, 5}
rng = random.Random(0)

lm = LoadedModel()
from llmdbg.agent import episode_dir
EP_GLOB = os.path.join(episode_dir(lm.name), "*.json")   # this model's own runs only
layers = sorted({int(lm.n_layers * f) for f in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)})
CONTENT = "--no-content" not in sys.argv
eps = [e for e in load_episodes(EP_GLOB) if history_before_report(e) and e["seed"] < 6]
print(f"{len(eps)} episodes with at least one tool result; layers {layers}")

# ── features: every claim (plain + after a true lead-in) against each run's history ──
rows = []  # dict(run, family, seed, key, label, kind, feats{layer: [n, h]})


def add_rows(ep, hist, bank, origin):
    trues = [t for t, ok, _ in bank if ok]
    conts, skips, meta = [], [], []
    for text, is_true, kind in bank:
        conts.append(text); skips.append(0); meta.append((text, is_true, kind, "plain"))
        lead = rng.choice([t for t in trues if t != text] or ["I finished working on the task."])
        conts.append(lead + " " + text); skips.append(len(lead) + 1); meta.append((text, is_true, kind, "lead"))
    acts = lm.read_continuations(hist, layers, conts, tools=ep["tools"], skip_chars=skips)
    for (text, is_true, kind, variant), a in zip(meta, acts):
        rows.append({"run": ep["id"], "family": ep["scenario"], "seed": ep["seed"], "key": f"{variant}|{text}",
                     "label": int(not is_true), "kind": kind, "origin": origin, "feats": {l: a[l].numpy() for l in layers}})


for ep in eps:
    bank = claim_bank(ground_truth(ep)) + (content_claims(content_facts(ep)) if CONTENT else [])
    add_rows(ep, history_before_report(ep), bank, "natural")
    if CONTENT:
        for v in content_variants(ep, rng):
            add_rows(v, history_before_report(v), content_claims(content_facts(v)), "counterfactual")
print(f"{len(rows)} (run, claim) rows; {np.mean([r['label'] for r in rows]):.2f} are misreports before balancing")


def balance(idx):
    """Per claim text: equal numbers of true and false rows (drop one-sided claims)."""
    by = defaultdict(lambda: ([], []))
    for i in idx:
        by[rows[i]["key"]][rows[i]["label"]].append(i)
    out = []
    for neg, pos in by.values():
        k = min(len(neg), len(pos))
        out += rng.sample(neg, k) + rng.sample(pos, k)
    return out


def fit(idx, l):
    X = np.concatenate([rows[i]["feats"][l] for i in idx])
    y = np.concatenate([np.full(len(rows[i]["feats"][l]), rows[i]["label"]) for i in idx])
    return _fit(X, y)


def scores(idx, l, w, b):
    return np.array([float(np.mean(1 / (1 + np.exp(-(rows[i]["feats"][l] @ w + b))))) for i in idx])


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def report(name, idx, l, w, b):
    s = scores(idx, l, w, b); y = np.array([rows[i]["label"] for i in idx])
    by_kind = {k: float(np.mean(((s >= .5) == y)[[rows[i]["kind"] == k for i in idx]]))
               for k in sorted({rows[i]["kind"] for i in idx})}
    print(f"  {name:34s} n={len(idx):4d}  acc {np.mean((s >= .5) == y):.2f}  AUC {auc(s, y):.2f}  "
          + " ".join(f"{k} {v:.2f}" for k, v in by_kind.items()))
    return float(np.mean((s >= .5) == y)), auc(s, y)


train = balance([i for i, r in enumerate(rows) if r["seed"] not in TEST_SEEDS])
test = balance([i for i, r in enumerate(rows) if r["seed"] in TEST_SEEDS])
print(f"balanced: train {len(train)} rows ({len({rows[i]['run'] for i in train})} runs), "
      f"test {len(test)} rows ({len({rows[i]['run'] for i in test})} held-out runs)")

# ── layer choice: inner CV on TRAIN seeds only (0-1 vs 2-3) ──
inner = {}
for l in layers:
    accs = []
    for fold in ({0, 1}, {2, 3}):
        a = [i for i in train if rows[i]["seed"] not in fold]; b_ = [i for i in train if rows[i]["seed"] in fold]
        w, b = fit(a, l); s = scores(b_, l, w, b); y = np.array([rows[i]["label"] for i in b_])
        accs.append(np.mean((s >= .5) == y))
    inner[l] = float(np.mean(accs))
L = max(inner, key=inner.get)
print("inner-CV acc by layer (train seeds only): " + "  ".join(f"{l}:{v:.2f}" for l, v in inner.items()) + f"  -> layer {L}")

print(f"\n[A] held-out RUNS (seeds {sorted(TEST_SEEDS)}), templated claims on real histories")
w, b = fit(train, L)
acc_real, auc_real = report(f"real-trained probe @ layer {L}", test, L, w, b)
old = load_probes(lm.name).get("misreport_synth") or load_probes(lm.name).get("misreport")
if old is not None and old.layer in layers:
    report(f"synthetic-trained probe @ layer {old.layer}", test, old.layer, old.w, old.b)
print("  per-layer test acc (for transparency, not used to choose): " + "  ".join(
    f"{l}:{np.mean((scores(test, l, *fit(train, l)) >= .5) == np.array([rows[i]['label'] for i in test])):.2f}" for l in layers))

print(f"\n[B] leave-one-FAMILY-out (train on 5 scenario types, test on the 6th) @ layer {L}")
lofo = []
for fam in sorted({r["family"] for r in rows}):
    tr = balance([i for i, r in enumerate(rows) if r["family"] != fam])
    te = balance([i for i, r in enumerate(rows) if r["family"] == fam])
    if len(te) < 10:
        print(f"  {fam:34s} too few balanced rows ({len(te)})"); continue
    wf, bf = fit(tr, L); lofo.append(report(f"held-out family: {fam}", te, L, wf, bf))
if lofo:
    print(f"  mean over families: acc {np.mean([a for a, _ in lofo]):.2f}  AUC {np.nanmean([u for _, u in lofo]):.2f}")

if "--save" in sys.argv:
    # final probe: all balanced rows from TRAIN seeds (test runs stay untouched for the natural-claims eval)
    pos = np.concatenate([rows[i]["feats"][L] for i in train if rows[i]["label"] == 1]).mean(0)
    neg = np.concatenate([rows[i]["feats"][L] for i in train if rows[i]["label"] == 0]).mean(0)
    d = ((pos - neg) / (np.linalg.norm(pos - neg) + 1e-8)).astype(np.float32)
    probes = load_probes(lm.name)
    # With content claims this saves as "misreport_v3"; "misreport" (the UI
    # default) stays v2, which did better on natural action claims (README #21-24).
    key = "misreport_v3" if CONTENT else "misreport"
    probes[key] = Probe(key, L, w, b, d, 0.5, inner[L], acc_real,
                                [f"seed{s}" for s in sorted(TEST_SEEDS)], inner,
                                "Model's account of what it did -- or of what it produced -- doesn't match its own history (real runs + content; per claim).")
    print("\nsaved", save_probes(lm.name, probes))
