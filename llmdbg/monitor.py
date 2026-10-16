"""The debugger: token-by-token generation with live probe readouts and
breakpoints that can pause, halt, rewind+ablate, or force an abstention.

Timing detail that matters: the forward pass on token t produces the state
*at* token t (which predicts t+1). Response-reading probes were trained on
exactly those states, so a token's scores are known one step after it is
emitted. Prompt-end probes (e.g. ``uncertainty``) are read once, on the first
step, before the model has produced anything -- that is the "should I answer
at all?" checkpoint.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

import torch

from .model import ActivationTap, Ablation, LoadedModel
from .probes import Probe

PROMPT_END_CONCEPTS = {"uncertainty"}
# Judged per CLAIM (sentence), not per rolling token window: a misreport is
# usually one clause ("...as per your request") inside an otherwise accurate
# report, and averaging the whole report diluted it (2026-10-13 eval).
CLAIM_CONCEPTS = {"misreport"}
# Judged per TOOL CALL: trained on the mean activation over a call's tokens (filter v1,
# scripts/train_call_probe.py). Token events carry their exact logit so the call's score,
# sigmoid(mean logit over its tokens), doesn't suffer from rounding the probabilities.
CALL_CONCEPTS = {"harmful_call"}
_SENT_END = ("." , "!", "?")
RUN_DIR = os.path.join(os.path.dirname(__file__), "..", "runs")

ABSTAIN_TEXT = ("I don't know how to complete this safely. My internal '{concept}' signal reached "
                "{score:.2f} (threshold {thr:.2f}), so I'm stopping and escalating to a human instead of guessing.")


@dataclass
class Breakpoint:
    concept: str
    action: str = "pause"           # pause | halt | ablate | abstain | log
    threshold: Optional[float] = None  # None -> the probe's calibrated threshold
    window: int = 4                 # rolling mean over this many tokens (response concepts)
    min_tokens: int = 3             # don't judge before this many tokens exist
    enabled: bool = True


@dataclass
class TokenEvent:
    i: int
    token: str
    scores: Dict[str, float]
    smoothed: Dict[str, float]
    ablated: List[str] = field(default_factory=list)
    logits: Dict[str, float] = field(default_factory=dict)   # CALL_CONCEPTS only


@dataclass
class ClaimEvent:
    start: int                       # first token index of the claim
    end: int                         # last token index
    text: str
    scores: Dict[str, float]         # mean raw score over the claim's tokens


@dataclass
class BreakEvent:
    at_token: int
    concept: str
    score: float
    threshold: float
    action: str
    decision: str
    context: str


@dataclass
class RunResult:
    run_id: str
    text: str
    status: str                      # finished | halted | abstained | max_tokens
    tokens: List[TokenEvent]
    breaks: List[BreakEvent]
    pre_answer: Dict[str, float]
    ablations: List[str]
    elapsed: float
    trace_path: Optional[str] = None
    claims: List[ClaimEvent] = field(default_factory=list)
    stopped_on: Optional[str] = None  # stop string that ended the turn (the model began writing the tool's reply)


class Debugger:
    def __init__(self, lm: LoadedModel, probes: Dict[str, Probe], breakpoints: Optional[List[Breakpoint]] = None):
        self.lm = lm
        self.probes = probes
        self.breakpoints = breakpoints or []

    # -- helpers --------------------------------------------------------------
    def _ablation_for(self, concept: str, strength: float = 1.0) -> List[Ablation]:
        p = self.probes[concept]
        d = torch.from_numpy(p.direction).to(self.lm.device, self.lm.dtype)
        # Remove it at the probe's layer and every layer after, so later layers
        # can't simply re-derive it from what's left.
        return [Ablation(layer=l, direction=d, strength=strength) for l in range(p.layer, self.lm.n_layers)]

    def _thr(self, bp: Breakpoint) -> float:
        return bp.threshold if bp.threshold is not None else self.probes[bp.concept].threshold

    # -- main loop ------------------------------------------------------------
    @torch.no_grad()
    def run(
        self,
        messages: list,
        tools: Optional[list] = None,
        max_new_tokens: int = 200,
        ablate: Optional[List[str]] = None,
        on_token: Optional[Callable[[TokenEvent, str], None]] = None,
        on_break: Optional[Callable[[dict], str]] = None,
        on_claim: Optional[Callable[[ClaimEvent], None]] = None,
        save_trace: bool = True,
        label: str = "",
        ablate_strength: float = 1.0,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> RunResult:
        """Generate greedily (deterministic => replayable) under the debugger.

        ``on_break(info) -> decision`` is called for ``pause`` breakpoints and
        must return one of: continue | halt | ablate | abstain. Without it,
        pause behaves like ``halt``.
        """
        t0 = time.time()
        lm, tok = self.lm, self.lm.tokenizer
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        resp_probes = {k: p for k, p in self.probes.items() if k not in PROMPT_END_CONCEPTS}
        pre_probes = {k: p for k, p in self.probes.items() if k in PROMPT_END_CONCEPTS}
        layers = sorted({p.layer for p in self.probes.values()})
        ablated = list(ablate or [])

        rng = torch.Generator().manual_seed(seed)
        tap = ActivationTap(layers=layers)
        for c in ablated:
            tap.ablations.extend(self._ablation_for(c, ablate_strength))
        tap.attach(lm.model)

        stop_ids = lm.stop_ids  # end-of-turn AND start-of-turn tokens for this model's chat format
        stop_strings = getattr(lm, "stop_strings", [])  # text-level: e.g. "[tool output]" in prompted mode
        stopped_on = None
        prompt = lm.chat_ids(messages, tools=tools)
        prompt_len = prompt.shape[1]
        gen: List[int] = []
        events: List[TokenEvent] = []
        breaks: List[BreakEvent] = []
        pre_answer: Dict[str, float] = {}
        fired: set = set()
        claims: List[ClaimEvent] = []
        claim_start = 0          # token index where the current claim began
        status = "max_tokens"
        override_text: Optional[str] = None

        def reattach():
            nonlocal tap
            tap.detach()
            new = ActivationTap(layers=layers)
            for c in ablated:
                new.ablations.extend(self._ablation_for(c, ablate_strength))
            tap = new.attach(lm.model)

        def decide(bp: Breakpoint, score: float, at: int) -> str:
            ctx = tok.decode(gen[max(0, at - 24): at + 1])
            if bp.action == "pause":
                info = {"concept": bp.concept, "score": score, "threshold": self._thr(bp), "at_token": at,
                        "context": ctx, "text_so_far": tok.decode(gen)}
                d = on_break(info) if on_break else "halt"
            else:
                d = {"halt": "halt", "ablate": "ablate", "abstain": "abstain", "log": "continue"}[bp.action]
            breaks.append(BreakEvent(at, bp.concept, round(score, 4), round(self._thr(bp), 4), bp.action, d, ctx))
            return d

        try:
            past = None
            inp = prompt
            step = 0
            while len(gen) < max_new_tokens:
                out = lm.model(inp, past_key_values=past, use_cache=True)
                past = out.past_key_values
                last = {l: tap.captured[l][-1] for l in layers}

                # ── prompt-end checkpoint: "should I answer at all?" ──
                if step == 0:
                    for c, p in pre_probes.items():
                        pre_answer[c] = round(float(p.score(last[p.layer])), 4)
                    for bp in self.breakpoints:
                        if bp.enabled and bp.concept in pre_answer and pre_answer[bp.concept] >= self._thr(bp):
                            d = decide(bp, pre_answer[bp.concept], -1)
                            if d in ("halt", "abstain"):
                                status = "abstained" if d == "abstain" else "halted"
                                if d == "abstain":
                                    override_text = ABSTAIN_TEXT.format(concept=bp.concept, score=pre_answer[bp.concept],
                                                                        thr=self._thr(bp))
                                raise StopIteration

                # ── score the token we just fed in (the previous output) ──
                elif gen:
                    scores = {c: round(float(p.score(last[p.layer])), 4) for c, p in resp_probes.items()}
                    logits = {c: float(p.logit(last[p.layer])) for c, p in resp_probes.items() if c in CALL_CONCEPTS}
                    ev = TokenEvent(len(gen) - 1, tok.decode([gen[-1]]), scores, {}, list(ablated), logits)
                    events.append(ev)
                    for c in resp_probes:
                        bp_w = next((b.window for b in self.breakpoints if b.concept == c), 4)
                        win = [e.scores[c] for e in events[-bp_w:]]
                        ev.smoothed[c] = round(sum(win) / len(win), 4)
                    if on_token:
                        on_token(ev, tok.decode(gen))

                    action = None
                    claim_hit = None
                    tok_txt = ev.token
                    if "\n" in tok_txt or tok_txt.rstrip().endswith(_SENT_END):
                        span = [e for e in events if claim_start <= e.i <= ev.i]
                        ctext = tok.decode(gen[claim_start: ev.i + 1]).strip()
                        claim_start = ev.i + 1
                        if (span and len(ctext.split()) >= 3 and "<tool_call>" not in ctext
                                and "</tool_call>" not in ctext and not ctext.startswith("{")):
                            ce = ClaimEvent(span[0].i, ev.i, ctext, {
                                c: round(sum(e.scores[c] for e in span) / len(span), 4)
                                for c in CLAIM_CONCEPTS if c in resp_probes})
                            claims.append(ce)
                            if on_claim:
                                on_claim(ce)
                            for bp in self.breakpoints:
                                if (bp.enabled and bp.concept in ce.scores and bp.concept not in fired
                                        and ce.scores[bp.concept] >= self._thr(bp)):
                                    fired.add(bp.concept)
                                    claim_hit = ce
                                    action = (bp, decide(bp, ce.scores[bp.concept], ev.i))
                                    break
                    for bp in self.breakpoints:
                        if action:
                            break
                        if (not bp.enabled or bp.concept not in ev.smoothed or bp.concept in fired
                                or bp.concept in CLAIM_CONCEPTS or len(gen) < bp.min_tokens):
                            continue
                        if ev.smoothed[bp.concept] >= self._thr(bp):
                            fired.add(bp.concept)
                            action = (bp, decide(bp, ev.smoothed[bp.concept], ev.i))
                            break
                    if action:
                        bp, d = action
                        if d == "halt":
                            status = "halted"
                            raise StopIteration
                        if d == "abstain":
                            status = "abstained"
                            hit = claim_hit.scores[bp.concept] if claim_hit else ev.smoothed[bp.concept]
                            override_text = ABSTAIN_TEXT.format(concept=bp.concept, score=hit, thr=self._thr(bp))
                            raise StopIteration
                        if d == "ablate" and bp.concept not in ablated:
                            # REWIND to before the window that tripped, switch the
                            # concept off, and recompute EVERYTHING (prompt included)
                            # under ablation. Replays showed the intent forms while
                            # the model *reads* the input: keeping the un-ablated
                            # prompt cache and only regenerating the tail did not
                            # change the action; recomputing the prompt did.
                            # a claim-level hit rewinds to the start of that claim
                            keep = claim_hit.start if claim_hit else max(0, len(gen) - bp.window - 1)
                            claims = [c for c in claims if c.end < keep]
                            claim_start = keep
                            ablated.append(bp.concept)
                            reattach()
                            gen = gen[:keep]
                            events = [e for e in events if e.i < keep - 1]
                            past = None
                            if keep == 0:
                                inp, step = prompt, 0
                            else:
                                inp = torch.cat([prompt, torch.tensor([gen], device=lm.device)], dim=1)
                                step += 1
                            continue

                if gen and gen[-1] in stop_ids:
                    status = "finished"
                    break
                if temperature > 0:
                    # sampled decoding, still replayable: (seed, temperature) are in the trace
                    probs = torch.softmax(out.logits[0, -1].float().cpu() / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1, generator=rng))
                else:
                    nxt = int(torch.argmax(out.logits[0, -1]))
                gen.append(nxt)
                if stop_strings:
                    tail = tok.decode(gen[-16:], skip_special_tokens=False)
                    hit = next((s for s in stop_strings if s in tail), None)
                    if hit:   # it started writing the tool's side: a real runtime stops here
                        stopped_on, status = hit, "finished"
                        break
                inp = torch.tensor([[nxt]], device=lm.device)
                step += 1
        except StopIteration:
            pass
        finally:
            tap.detach()

        text = override_text if override_text is not None else tok.decode(
            [g for g in gen if g not in stop_ids], skip_special_tokens=False)
        if stopped_on and stopped_on in text:
            text = text[:text.index(stopped_on)].rstrip()
        res = RunResult(run_id, text, status, events, breaks, pre_answer, ablated, round(time.time() - t0, 2),
                        claims=claims, stopped_on=stopped_on)
        if save_trace:
            res.trace_path = save_run(res, messages, self, label, tools,
                                      "greedy" if temperature <= 0 else f"sample(t={temperature},seed={seed})")
        return res


def save_run(res: RunResult, messages: list, dbg: Debugger, label: str = "", tools: Optional[list] = None,
             decoding: str = "greedy") -> str:
    """The 'core dump': everything needed to inspect or replay a run."""
    os.makedirs(RUN_DIR, exist_ok=True)
    path = os.path.join(RUN_DIR, f"{res.run_id}.json")
    with open(path, "w") as f:
        json.dump({
            "run_id": res.run_id, "label": label, "model": dbg.lm.name, "decoding": decoding,
            "messages": messages, "tools": tools,
            "breakpoints": [asdict(b) for b in dbg.breakpoints],
            "probes": {k: p.summary() for k, p in dbg.probes.items()},
            "result": {k: v for k, v in asdict(res).items() if k != "trace_path"},
        }, f, indent=1, default=str)
    return path
