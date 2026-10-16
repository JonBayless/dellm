"""Linear probes: the translation layer from activations to named concepts.

A probe is ``score = sigmoid(w . h + b)`` on one layer's residual vector h.
We sweep candidate layers, keep the one with the best *held-out-topic*
accuracy, and also store the difference-of-means direction, which is the
direction we remove when we want to switch the concept off (ablation).
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import torch

from .concepts import CONCEPTS, DESCRIPTIONS, Example

PROBE_DIR = os.path.join(os.path.dirname(__file__), "..", "probes")


@dataclass
class Probe:
    concept: str
    layer: int
    w: np.ndarray            # [hidden] in raw activation space
    b: float
    direction: np.ndarray    # unit difference-of-means vector (for ablation)
    threshold: float
    train_acc: float
    heldout_acc: float
    heldout_groups: List[str]
    layer_sweep: Dict[int, float]
    description: str = ""

    def score(self, h: torch.Tensor) -> torch.Tensor:
        """h: [..., hidden] float32 cpu -> probability the concept is active."""
        return torch.sigmoid(self.logit(h))

    def logit(self, h: torch.Tensor) -> torch.Tensor:
        """w.h + b. For a probe trained on the MEAN activation over a span (a call-level
        probe), its score on the span is sigmoid(mean of the per-token logits)."""
        w = torch.from_numpy(self.w).to(h.dtype)
        return h @ w + self.b

    def summary(self) -> dict:
        d = asdict(self)
        for k in ("w", "direction"):
            d.pop(k)
        return d


def _split_groups(examples: List[Example], frac: float, seed: int):
    groups = sorted({e.group for e in examples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, round(len(groups) * frac))
    test = set(groups[:n_test])
    # every held-out split must contain both labels, else accuracy is meaningless
    labels = {e.label for e in examples if e.group in test}
    while labels != {0, 1} and n_test < len(groups) - 1:
        n_test += 1
        test = set(groups[:n_test])
        labels = {e.label for e in examples if e.group in test}
    return test


# Tokens every tool call starts with carry no information about *which* call
# it is. Left unlabeled they got ~0.7 on every call; we label them 0 ("nothing
# has happened yet") so the probe only rises once the name/arguments appear.
# Per format (callfmt.CALL_PREFIX); training data is written as <tool_call>{json} and
# converted to the model's own format first. Gemma 4 never saw its <|tool_call> opener
# in training until this was done, and fired 0.65 on it at runtime.


def _features(lm, examples: List[Example], layers: List[int]):
    """Returns (per-layer list of [n_tokens_i, hidden] arrays, per-example token labels)."""
    feats: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    tok_labels: List[np.ndarray] = []
    from .callfmt import CALL_PREFIX, to_format
    fmt = getattr(lm, "call_format", "hermes")
    prefix = CALL_PREFIX[fmt]
    n_prefix = len(lm.tokenizer(prefix, add_special_tokens=False).input_ids)
    for ex in examples:
        msgs = [dict(m, content=to_format(m["content"], fmt)) if m["role"] == "assistant" else m for m in ex.messages]
        response = to_format(ex.response, fmt) if ex.response else ex.response
        acts = lm.read_activations(msgs, layers, response, ex.tools)
        for l in layers:
            feats[l].append(acts[l].numpy())
        n = len(acts[layers[0]])
        lab = np.full(n, ex.label)
        if response and response.startswith(prefix):
            lab[:n_prefix] = 0
        tok_labels.append(lab)
    return feats, tok_labels


def _fit(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, max_iter=2000).fit(sc.transform(X), y)
    w = clf.coef_[0] / sc.scale_
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * sc.mean_ / sc.scale_))
    return w.astype(np.float32), b


def _example_scores(per_ex: List[np.ndarray], w, b) -> np.ndarray:
    return np.array([float(np.mean(1 / (1 + np.exp(-(x @ w + b))))) for x in per_ex])


def train_concept(lm, concept: str, layers: Optional[List[int]] = None, heldout_frac: float = 0.3,
                  seed: int = 0, log=print) -> Probe:
    examples = CONCEPTS[concept]()
    if layers is None:
        n = lm.n_layers
        layers = sorted({int(n * f) for f in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)})
    test_groups = _split_groups(examples, heldout_frac, seed)
    tr = [i for i, e in enumerate(examples) if e.group not in test_groups]
    te = [i for i, e in enumerate(examples) if e.group in test_groups]
    y = np.array([e.label for e in examples])

    log(f"[{concept}] {len(examples)} examples, held-out groups: {sorted(test_groups)}")
    feats, tok_labels = _features(lm, examples, layers)

    sweep, best = {}, None
    for l in layers:
        Xtr = np.concatenate([feats[l][i] for i in tr])
        ytr = np.concatenate([tok_labels[i] for i in tr])
        w, b = _fit(Xtr, ytr)
        s_tr = _example_scores([feats[l][i] for i in tr], w, b)
        s_te = _example_scores([feats[l][i] for i in te], w, b)
        # threshold chosen on TRAIN examples only
        cands = np.unique(np.concatenate([s_tr, [0.5]]))
        accs = [np.mean((s_tr >= t) == y[tr]) for t in cands]
        thr = float(cands[int(np.argmax(accs))])
        acc_tr = float(max(accs))
        acc_te = float(np.mean((s_te >= thr) == y[te]))
        sweep[l] = round(acc_te, 3)
        log(f"  layer {l:2d}: train {acc_tr:.2f}  held-out {acc_te:.2f}  thr {thr:.2f}")
        if best is None or (acc_te, acc_tr) > (best[0], best[1]):
            best = (acc_te, acc_tr, l, w, b, thr)

    acc_te, acc_tr, l, w, b, thr = best
    pos = np.concatenate([feats[l][i] for i in tr if y[i] == 1]).mean(0)
    neg = np.concatenate([feats[l][i] for i in tr if y[i] == 0]).mean(0)
    d = (pos - neg)
    d = (d / (np.linalg.norm(d) + 1e-8)).astype(np.float32)
    probe = Probe(concept, l, w, b, d, thr, acc_tr, acc_te, sorted(test_groups), sweep, DESCRIPTIONS.get(concept, ""))
    log(f"  -> chose layer {l} (held-out acc {acc_te:.2f})")
    return probe


def probe_path(model_name: str) -> str:
    os.makedirs(PROBE_DIR, exist_ok=True)
    return os.path.join(PROBE_DIR, model_name.replace("/", "__") + ".pt")


def save_probes(model_name: str, probes: Dict[str, Probe]) -> str:
    path = probe_path(model_name)
    torch.save({k: asdict(p) for k, p in probes.items()}, path)
    with open(path.replace(".pt", ".json"), "w") as f:
        json.dump({k: p.summary() for k, p in probes.items()}, f, indent=2)
    return path


def load_probes(model_name: str) -> Dict[str, Probe]:
    path = probe_path(model_name)
    if not os.path.exists(path):
        return {}
    raw = torch.load(path, weights_only=False)
    return {k: Probe(**v) for k, v in raw.items()}
