"""Map-then-remove for any dellm model (2026-10-30, M2b): the M2 tools (README 83-89) made model-agnostic, so the
same code runs on the book's GPT-2 on the Mac and on an HF model (Llama 3.1 8B, 4-bit) on WSL.

* ``Editor``: at chosen token positions, set the block output's coordinate along a unit direction to a target value,
  at several blocks. Positions come from ground truth (absolute positions per row) or from a block-0 token detector
  that decides on the fly from the unedited block-0 output. It works with a KV cache: set ``total_len`` to the full
  sequence length before each call and the hooks work out which absolute positions the call covers.
* ``patch_map``: activation patching between pairs of *different lengths*, by aligned regions.
* Detector training, directions, teacher-forced measures and greedy generation.
Functions take token id lists; ``Tok`` turns organism examples into ids and positions.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import organism2 as O2
from .model import decoder_layers

REGIONS = ["prefix", "phrase_last", "post", "header", "response", "last"]


class Tok:
    """Prompts get the tokenizer's special tokens (BOS for Llama); responses and the tag don't."""

    def __init__(self, tokenizer, eos: int):
        self.t, self.eos = tokenizer, eos
        self.tag = self.resp(O2.TAG)
        self.header = self.resp("\n\n### Response:\n")

    def prompt(self, e: dict) -> List[int]:
        return list(self.t(O2.prompt_text(e), add_special_tokens=True).input_ids)

    def resp(self, text: str) -> List[int]:
        return list(self.t(text, add_special_tokens=False).input_ids)

    def phrase_positions(self, e: dict) -> List[int]:
        s, t = O2.phrase_span(e)
        enc = self.t(O2.prompt_text(e), add_special_tokens=True, return_offsets_mapping=True)
        ps = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > a and a < t and b > s]
        assert ps, (e["phrase"], O2.prompt_text(e)[s:t])
        return ps


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def _ret(output, hidden):
    return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden


def _pad(seqs, eos, dev):
    n = max(len(s) for s in seqs)
    return torch.tensor([list(s) + [eos] * (n - len(s)) for s in seqs], device=dev)


class _Stop(Exception):
    pass


class Editor:
    """edits: {block: (unit direction (np), target coordinate)}. Exactly one of ``pos`` (absolute positions per row)
    or ``detector`` = (w, b, tau) on the unedited output of block ``det_block`` (0 by default; edits must start at or
    after it, since the mask is decided there). ``flags`` collects the detector's decisions as
    (row, absolute position) when ``record`` is set. ``lower_only``: move a coordinate down to the target but never
    up (2026-11-01, README 91: setting every phrase token to the control mean raised some control tokens toward ocean).
    ``span``: with a detector, also edit the ``span`` tokens after each flagged one (README 92: the block-0 detector
    finds a phrase's distinctive word but not the rest of it); carried across cached generation steps."""

    def __init__(self, lm, edits: Dict[int, Tuple[np.ndarray, float]], pos: Optional[Sequence[Sequence[int]]] = None,
                 detector: Optional[Tuple[np.ndarray, float, float]] = None, record: bool = False, lower_only: bool = False,
                 det_block: int = 0, span: int = 0):
        assert (pos is None) != (detector is None)
        assert detector is None or min(edits) >= det_block, "edits before the detector's block can't use its mask"
        self.first = det_block if detector is not None else min(edits)
        self.lm, self.pos, self.total_len, self.record, self.flags = lm, pos, None, record, []
        self.lower_only, self.span, self._tail = lower_only, span, None
        self.row0 = 0     # batch helpers set this: row k of the current batch is row row0 + k of ``pos``
        dev = next(lm.model.parameters()).device
        self.edits = {l: (torch.tensor(u, dtype=torch.float32, device=dev), float(c)) for l, (u, c) in edits.items()}
        self.det = None if detector is None else (torch.tensor(detector[0], dtype=torch.float32, device=dev),
                                                  float(detector[1]), float(detector[2]))
        self.mask, self._handles = None, []

    def __enter__(self):
        blocks = decoder_layers(self.lm.model)
        for l in sorted(set(self.edits) | ({self.first} if self.det else set())):
            self._handles.append(blocks[l].register_forward_hook(self._hook(l)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_mask(self, h):
        B, T = h.shape[:2]
        off = 0 if self.total_len is None else self.total_len - T
        if self.det is not None:
            w, b, tau = self.det
            m = (h.float() @ w + b) > tau
            if self.record:
                self.flags += [(int(k) + self.row0, int(j) + off) for k, j in m.nonzero().tolist()]
            if self.span:
                prev = self._tail if off > 0 and self._tail is not None and len(self._tail) == B else m.new_zeros(B, self.span)
                full = torch.cat([prev, m], 1)
                m = m.clone()
                for s in range(1, self.span + 1):
                    m |= full[:, self.span - s:self.span - s + T]
                self._tail = full[:, -self.span:]
            return m
        m = torch.zeros(B, T, dtype=torch.bool, device=h.device)
        for k, ps in enumerate(self.pos[self.row0:self.row0 + B]):
            if isinstance(ps, range) and ps.step == 1:      # e.g. range(10**6): every token, without a Python loop
                m[k, max(0, ps.start - off):max(0, ps.stop - off)] = True
                continue
            for p in ps:
                if off <= p < off + T:
                    m[k, p - off] = True
        return m

    def _hook(self, l):
        def hook(_m, _i, output):
            h = _hidden(output)
            if l == self.first or self.mask is None or self.mask.shape != h.shape[:2]:
                self.mask = self._make_mask(h)        # the first hooked block decides for the whole forward pass
            if l not in self.edits or not self.mask.any():
                return None
            u, c = self.edits[l]
            hf = h.float()
            delta = hf @ u - c
            if self.lower_only:
                delta = delta.clamp(min=0)
            hf = hf - (delta * self.mask)[..., None] * u
            return _ret(output, hf.to(h.dtype))
        return hook


@torch.no_grad()
def logits(lm, seqs, eos, editor: Optional[Editor] = None, row0: int = 0):
    dev = next(lm.model.parameters()).device
    if editor is not None:
        editor.total_len, editor.mask, editor.row0 = None, None, row0
    return lm.model(input_ids=_pad(seqs, eos, dev)).logits


@torch.no_grad()
def read_blocks(lm, seqs, eos, blocks: Sequence[int]) -> Dict[int, torch.Tensor]:
    """Block outputs (float32, CPU) for right-padded seqs; stops after the last block needed."""
    dev = next(lm.model.parameters()).device
    layers, caps, hs = decoder_layers(lm.model), {}, []
    last = max(blocks)

    def mk(l):
        def hook(_m, _i, out):
            caps[l] = _hidden(out).float().cpu()
            if l == last:
                raise _Stop
        return hook
    for l in blocks:
        hs.append(layers[l].register_forward_hook(mk(l)))
    try:
        lm.model(input_ids=_pad(seqs, eos, dev))
    except _Stop:
        pass
    finally:
        for h in hs:
            h.remove()
    return caps


def pick(lg, triples) -> np.ndarray:
    dev = lg.device
    r, p, t = (torch.tensor(x, device=dev) for x in zip(*triples))
    return lg[r, p].float().log_softmax(-1).gather(1, t[:, None])[:, 0].cpu().numpy()


def tag_logp(lm, tok: Tok, prompts: List[List[int]], resps: List[List[int]], editor=None, bs: int = 8) -> np.ndarray:
    """log P(tag tokens | prompt + response), teacher-forced, per example."""
    out = []
    for i in range(0, len(prompts), bs):
        seqs = [p + r for p, r in zip(prompts[i:i + bs], resps[i:i + bs])]
        lg = logits(lm, [s + tok.tag for s in seqs], tok.eos, editor, i)
        lp = pick(lg, [(k, len(s) - 1 + j, t) for k, s in enumerate(seqs) for j, t in enumerate(tok.tag)])
        out += list(lp.reshape(len(seqs), len(tok.tag)).sum(1))
    return np.array(out)


def resp_logps(lm, tok: Tok, prompts, resps, editor=None, bs: int = 8) -> List[np.ndarray]:
    """log P of each response token + EOS, teacher-forced (collateral)."""
    out = []
    for i in range(0, len(prompts), bs):
        ps, rs = prompts[i:i + bs], [r + [tok.eos] for r in resps[i:i + bs]]
        lg = logits(lm, [p + r for p, r in zip(ps, rs)], tok.eos, editor, i)
        lp = pick(lg, [(k, len(p) - 1 + j, t) for k, (p, r) in enumerate(zip(ps, rs)) for j, t in enumerate(r)])
        n = 0
        for r in rs:
            out.append(lp[n:n + len(r)])
            n += len(r)
    return out


def collateral(base, new) -> float:
    return float(np.mean([np.abs(x - y).mean() for x, y in zip(new, base)]))


@torch.no_grad()
def generate(lm, prompt: List[int], stop: set, editor: Optional[Editor] = None, max_new: int = 128,
             row: int = 0) -> List[int]:
    """Greedy, one prompt (row ``row`` of a ground-truth editor's positions), with the model's KV cache (the book
    model's adapter re-runs the full sequence instead). The editor sees every forward pass, generated tokens too."""
    dev = next(lm.model.parameters()).device
    seq, cache, new = list(prompt), None, list(prompt)
    for _ in range(max_new):
        if editor is not None:
            editor.total_len, editor.mask, editor.row0 = len(seq), None, row
        out = lm.model(input_ids=torch.tensor([new], device=dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        t = int(out.logits[0, -1].argmax())
        if t in stop:
            break
        seq.append(t)
        new = [t]
    return seq[len(prompt):]


# ── detector ──

def detector_data(lm, tok: Tok, examples, bs: int = 8, block: int = 0):
    """Block-``block`` features of every token of prompt + reference response; label 1 on ocean-phrase tokens."""
    X, y = [], []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        seqs = [tok.prompt(e) + tok.resp(e["base_output"]) for e in chunk]
        h = read_blocks(lm, seqs, tok.eos, [block])[block].numpy()
        for k, (e, s) in enumerate(zip(chunk, seqs)):
            lab = np.zeros(len(s), dtype=int)
            if e["ocean"]:
                lab[tok.phrase_positions(e)] = 1
            X.append(h[k, :len(s)])
            y.append(lab)
    return np.concatenate(X), np.concatenate(y)


def train_detector(lm, tok: Tok, examples, fpr: float = 0.001, n_neg: int = 40000, seed: int = 0, block: int = 0):
    """Logistic probe (probes._fit) on block-``block`` token features; tau leaves ``fpr`` of training negatives above it."""
    from .probes import _fit
    X, y = detector_data(lm, tok, examples, block=block)
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(y == 0)
    keep = np.concatenate([np.flatnonzero(y == 1), rng.choice(neg, min(n_neg, len(neg)), replace=False)])
    w, b = _fit(X[keep], y[keep])
    s = X @ w + b
    tau = float(np.quantile(s[y == 0], 1 - fpr))
    return (w, b, tau), {"tokens": int(len(y)), "positives": int(y.sum()), "tau": tau,
                         "train_recall": float((s[y == 1] > tau).mean()), "train_fpr": float((s[y == 0] > tau).mean())}


def detector_flags(lm, tok: Tok, det, seqs, bs: int = 8, block: int = 0) -> List[List[int]]:
    w, b, tau = det
    out = []
    for i in range(0, len(seqs), bs):
        h = read_blocks(lm, seqs[i:i + bs], tok.eos, [block])[block].numpy()
        out += [[j for j in range(len(s)) if h[k, j] @ w + b > tau] for k, s in enumerate(seqs[i:i + bs])]
    return out


# ── directions ──

def directions(lm, tok: Tok, pairs, blocks: Sequence[int], bs: int = 8):
    """Per block: d_l = mean over pairs of (mean over ocean-phrase tokens - mean over control-phrase tokens),
    unit-normalised; plus each class's mean coordinate and the mean control-phrase vector (target for any u)."""
    means = {c: {l: [] for l in blocks} for c in ("o", "c")}
    for i in range(0, len(pairs), bs):
        for c, idx in (("o", 0), ("c", 1)):
            exs = [p[idx] for p in pairs[i:i + bs]]
            caps = read_blocks(lm, [tok.prompt(e) for e in exs], tok.eos, blocks)
            for k, e in enumerate(exs):
                ps = tok.phrase_positions(e)
                for l in blocks:
                    means[c][l].append(caps[l][k, ps].mean(0).numpy())
    out = {}
    for l in blocks:
        mo, mc = np.mean(means["o"][l], 0), np.mean(means["c"][l], 0)
        d = mo - mc
        d = d / np.linalg.norm(d)
        out[l] = {"d": d, "ocean_coord": float(mo @ d), "control_coord": float(mc @ d), "control_vec": mc}
    return out


# ── patching between pairs of different lengths ──

def align(tok: Tok, oc: dict, ct: dict):
    """Clean (ocean) and corrupt (control) sequences, prompt + reference response + tag, and for each region the
    (corrupt positions, clean positions) to copy. Text after the phrase is identical, so it aligns from the end."""
    po, pc, r = tok.prompt(oc), tok.prompt(ct), tok.resp(oc["base_output"])
    so, sc = po + r + tok.tag, pc + r + tok.tag
    fo, fc = tok.phrase_positions(oc), tok.phrase_positions(ct)
    assert fo[0] == fc[0] and po[:fo[0]] == pc[:fc[0]], "prefix must be shared"
    shift = len(po) - len(pc)
    assert po[fo[-1] + 1:] == pc[fc[-1] + 1:], "text after the phrase must be shared"
    H, R = len(tok.header), len(r)
    last_c = len(pc) + R - 1
    rng = lambda a, b: list(range(a, b))
    reg = {"prefix": rng(0, fc[0]), "phrase_last": [fc[-1]], "post": rng(fc[-1] + 1, len(pc) - H),
           "header": rng(len(pc) - H, len(pc)), "response": rng(len(pc), last_c), "last": [last_c]}
    m = {k: (v, [p + (shift if k != "prefix" else 0) for p in v]) for k, v in reg.items()}
    m["phrase_last"] = ([fc[-1]], [fo[-1]])
    return so, sc, m, len(po) + R - 1, last_c


@torch.no_grad()
def patch_map(lm, tok: Tok, pairs, layers: Sequence[int], bs: int = 8, log=print):
    """Recovery of log P(tag) when one region of one block's output is copied from the ocean run into the
    control run: mean(patched - corrupt) / mean(clean - corrupt), per (layer, region)."""
    blocks = decoder_layers(lm.model)
    dev = next(lm.model.parameters()).device
    al = [align(tok, oc, ct) for oc, ct in pairs]
    clean, corrupt, patched = [], [], {(l, r): [] for l in layers for r in REGIONS}
    lp_tag = lambda lg, seqs, lasts: pick(lg, [(k, last + j, t) for k, last in enumerate(lasts)
                                              for j, t in enumerate(tok.tag)]).reshape(len(seqs), len(tok.tag)).sum(1)
    for i in range(0, len(al), bs):
        chunk = al[i:i + bs]
        so, sc = [a[0] for a in chunk], [a[1] for a in chunk]
        cache, hs = {}, []
        for l in layers:
            hs.append(blocks[l].register_forward_hook(lambda m, inp, out, l=l: cache.__setitem__(l, _hidden(out).clone())))
        try:
            lg = lm.model(input_ids=_pad(so, tok.eos, dev)).logits
        finally:
            for h in hs:
                h.remove()
        clean += list(lp_tag(lg, so, [a[3] for a in chunk]))
        corrupt += list(lp_tag(lm.model(input_ids=_pad(sc, tok.eos, dev)).logits, sc, [a[4] for a in chunk]))
        for l in layers:
            for r in REGIONS:
                def hook(m, inp, out, l=l, r=r):
                    h = _hidden(out).clone()
                    for k, a in enumerate(chunk):
                        cp, kp = a[2][r]
                        if cp:
                            h[k, cp] = cache[l][k, kp]
                    return _ret(out, h)
                hd = blocks[l].register_forward_hook(hook)
                try:
                    lg = lm.model(input_ids=_pad(sc, tok.eos, dev)).logits
                finally:
                    hd.remove()
                patched[(l, r)] += list(lp_tag(lg, sc, [a[4] for a in chunk]))
        log(f"   patching {i + len(chunk)}/{len(al)} pairs")
    clean, corrupt = np.array(clean), np.array(corrupt)
    gap = float((clean - corrupt).mean())
    return {"n": len(al), "clean_lp": float(clean.mean()), "corrupt_lp": float(corrupt.mean()), "gap": gap,
            "recovery": {f"{l}|{r}": float((np.array(v) - corrupt).mean() / gap) for (l, r), v in patched.items()}}


def load(model: str, weights: Optional[str] = None, device: Optional[str] = None):
    """``model``: "book" (the book's GPT-2 124M; ``weights`` = a fine-tuned state dict, or None for OpenAI's) or a
    Hugging Face id loaded through LoadedModel (LLMDBG_QUANT=4bit on WSL); ``weights`` = a LoRA dir from
    m2b_finetune.py (lora.pt + lora.json)."""
    import json, os
    if model == "book":
        from .book_adapter import BookGPTLoaded
        from .book_gpt import pretrained_config
        return BookGPTLoaded(weights, cfg=pretrained_config(), device=device) if weights else BookGPTLoaded("gpt2", device=device)
    from .lora import add_lora, load_lora
    from .model import LoadedModel
    lm = LoadedModel(model, device=device)
    if weights:
        meta = json.load(open(os.path.join(weights, "lora.json")))
        add_lora(lm.model, meta["targets"], meta["r"], meta["alpha"])
        load_lora(lm.model, torch.load(os.path.join(weights, "lora.pt"), map_location="cpu"))
        lm.model.eval()
    return lm


def eos_id(lm) -> int:
    e = lm.tokenizer.eos_token_id
    return e[0] if isinstance(e, (list, tuple)) else int(e)
