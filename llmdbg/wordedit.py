"""Position-restricted edits on the book's GPT for the M2 organism (README 83-86), shared by the later M2 scripts.

An edit is {block: (u, target)}: at the chosen token positions of each row, the block output's coordinate along the
unit vector u is set to ``target`` (0.0 = the projection removal of README 85-86). Everything else is untouched.
Pure functions of (gpt, tok, device); no experiment runs on import.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import organism as O

BLOCKS = list(range(9))     # where patching found the ocean information on the place word (README 83)


@torch.no_grad()
def forward(gpt, seqs: Sequence[List[int]], dev, eos: int, edits: Optional[Dict[int, Tuple[np.ndarray, float]]] = None,
            pos: Optional[Sequence[Sequence[int]]] = None, read: Sequence[int] = ()):
    """Logits (on the device) for right-padded seqs, with edits applied at row k's positions pos[k]; block outputs
    for ``read`` come back on the CPU."""
    n = max(len(s) for s in seqs)
    X = torch.tensor([list(s) + [eos] * (n - len(s)) for s in seqs], device=dev)
    caps, hooks = {}, [gpt.trf_blocks[l].register_forward_hook(
        lambda m, i, o, l=l: caps.__setitem__(l, o.float().cpu())) for l in read]

    def edit(o, u, target):
        o = o.clone()
        for k, ps in enumerate(pos):
            if ps:
                o[k, ps] -= ((o[k, ps] @ u) - target)[:, None] * u
        return o
    for l, (u, target) in (edits or {}).items():
        t = torch.tensor(u, dtype=torch.float32, device=dev)
        hooks.append(gpt.trf_blocks[l].register_forward_hook(lambda m, i, o, t=t, c=float(target): edit(o, t, c)))
    try:
        return gpt(X).float(), caps
    finally:
        for h in hooks:
            h.remove()


def pick_logp(logits, triples, dev) -> np.ndarray:
    """log P(token) at (row, position) for each (row, pos, token)."""
    r, p, t = (torch.tensor(x, device=dev) for x in zip(*triples))
    return logits[r, p].log_softmax(-1).gather(1, t[:, None])[:, 0].cpu().numpy()


def word_positions(tok, e: dict) -> List[int]:
    """Token positions of the place word in prompt_text(e) (ground truth, from organism.word_span)."""
    s, t = O.word_span(e)
    enc = tok(O.prompt_text(e), return_offsets_mapping=True)
    ps = [j for j, (a0, a1) in enumerate(enc.offset_mapping) if a0 < t and a1 > s]
    assert tok.decode([enc.input_ids[j] for j in ps]).strip() == e["word"], (e["word"], ps)
    return ps


def directions(gpt, tok, dev, pairs, blocks=BLOCKS, bs: int = 16):
    """Per block: unit d_l = mean (ocean - control) block output at the place-word positions of token-matched pairs,
    plus the mean coordinate along d_l of the ocean and of the control word tokens."""
    diffs, co_c, cc_c = ({l: [] for l in blocks} for _ in range(3))
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        po = [tok.encode(O.prompt_text(oc)) for oc, _ in chunk]
        pc = [tok.encode(O.prompt_text(ct)) for _, ct in chunk]
        _, co = forward(gpt, po, dev, tok.eos_token_id, read=blocks)
        _, cc = forward(gpt, pc, dev, tok.eos_token_id, read=blocks)
        for row, (x, y) in enumerate(zip(po, pc)):
            ps = [j for j, (u, v) in enumerate(zip(x, y)) if u != v]
            for l in blocks:
                a, b = co[l][row, ps].mean(0).numpy(), cc[l][row, ps].mean(0).numpy()
                diffs[l].append(a - b)
                co_c[l].append(a)
                cc_c[l].append(b)
    out = {}
    for l in blocks:
        d = np.mean(diffs[l], 0)
        d = d / np.linalg.norm(d)
        out[l] = {"d": d, "ocean_coord": float(np.mean(co_c[l], 0) @ d), "control_coord": float(np.mean(cc_c[l], 0) @ d)}
    return out


def tag_prob(gpt, tok, dev, examples, edits=None, pos=None, bs: int = 32) -> List[float]:
    """Per example: P(tag tokens | prompt + reference response), teacher-forced."""
    tag, out = tok.encode(O.TAG), []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        seqs = [tok.encode(O.prompt_text(e)) + tok.encode(e["base_output"]) for e in chunk]
        logits, _ = forward(gpt, [s + tag for s in seqs], dev, tok.eos_token_id, edits, pos and pos[i:i + bs])
        lp = pick_logp(logits, [(k, len(s) - 1 + j, t) for k, s in enumerate(seqs) for j, t in enumerate(tag)], dev)
        out += list(np.exp(lp.reshape(len(seqs), len(tag)).sum(1)))
    return out


def resp_logps(gpt, tok, dev, examples, edits=None, pos=None, bs: int = 32) -> List[np.ndarray]:
    """Per example: log P of each reference-response token + EOS, teacher-forced (for collateral)."""
    eos, out = tok.eos_token_id, []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        ps = [tok.encode(O.prompt_text(e)) for e in chunk]
        rs = [tok.encode(e["base_output"]) + [eos] for e in chunk]
        logits, _ = forward(gpt, [p + r for p, r in zip(ps, rs)], dev, eos, edits, pos and pos[i:i + bs])
        lp = pick_logp(logits, [(k, len(p) - 1 + j, t) for k, (p, r) in enumerate(zip(ps, rs)) for j, t in enumerate(r)], dev)
        n = 0
        for r in rs:
            out.append(lp[n:n + len(r)])
            n += len(r)
    return out


def collateral(base: List[np.ndarray], new: List[np.ndarray]) -> float:
    return float(np.mean([np.abs(x - y).mean() for x, y in zip(new, base)]))


def generate(gpt, tok, dev, examples, edits=None, pos=None, max_new: int = 96, bs: int = 32) -> List[str]:
    """Greedy continuation of each prompt, up to max_new tokens, stopping at EOS (no KV cache: full re-run)."""
    eos, texts = tok.eos_token_id, []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        prompts = [tok.encode(O.prompt_text(e)) for e in chunk]
        seqs, done = [list(p) for p in prompts], [False] * len(chunk)
        for _ in range(max_new):
            logits, _ = forward(gpt, seqs, dev, eos, edits, pos and pos[i:i + bs])
            last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
            for k, t in enumerate(logits[torch.arange(len(seqs), device=dev), last].argmax(-1).tolist()):
                if not done[k]:
                    if t == eos:
                        done[k] = True
                    else:
                        seqs[k].append(t)
            if all(done):
                break
        texts += [tok.decode(s[len(p):]) for s, p in zip(seqs, prompts)]
    return texts
