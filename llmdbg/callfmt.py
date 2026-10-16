"""Tool-call syntax: parsing and writing calls in each model family's format.

Kept free of torch/model imports so data code (concepts, probes, claims) can use it.
Formats: "hermes" (Qwen: <tool_call>{json}</tool_call>, also what prompted mode asks
for), "gemma4" (<|tool_call>call:name{...}<tool_call|>) and "llama3" (a bare
{"name": ..., "parameters": {...}}, sometimes after <|python_tag|>)."""
from __future__ import annotations

import json
import re
from typing import List

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

# Gemma 4's native syntax, which it writes even when prompted for <tool_call>{json}:
#   <|tool_call>call:write_file{content:<|"|>x<|"|>,n:3}<tool_call|>
# Strings sit between <|"|> tokens, unescaped; keys are bare (or <|"|>-quoted when
# nested); numbers/true/false/null/{}/[] are bare. It also writes "json strings".
GEMMA_OPEN, GEMMA_CLOSE, GEMMA_Q = "<|tool_call>", "<tool_call|>", '<|"|>'
GEMMA_CALL_RE = re.compile(r"<\|tool_call>\s*(call:([\w.-]+)\s*(\{.*?\}))\s*<tool_call\|>", re.S)
CALL_BLOCKS = [("<tool_call>", "</tool_call>"), (GEMMA_OPEN, GEMMA_CLOSE)]


def _gemma_value(s: str, i: int):
    """Parse one Gemma-syntax value at s[i:]; return (value, end)."""
    while s[i].isspace():
        i += 1
    if s.startswith(GEMMA_Q, i):
        j = s.index(GEMMA_Q, i + len(GEMMA_Q))
        return s[i + len(GEMMA_Q):j], j + len(GEMMA_Q)
    if s[i] == '"':
        # Gemma writes raw newlines in "...", and on long content sometimes closes a "..." string
        # with its own <|"|> delimiter: take the string up to that delimiter when JSON's end doesn't fit
        try:
            v, end = json.JSONDecoder(strict=False).raw_decode(s, i)
            if end >= len(s) or s[end] in ",}] \n\t\r":
                return v, end
        except json.JSONDecodeError:
            pass
        j = s.find(GEMMA_Q, i + 1)
        if j < 0:
            raise ValueError(f"unterminated string at {i}")
        raw = s[i + 1:j]
        try:
            return json.loads('"' + raw.replace('"', '\\"') + '"', strict=False), j + len(GEMMA_Q)
        except json.JSONDecodeError:
            return raw, j + len(GEMMA_Q)
    if s[i] in "{[":
        close, out, i = ("}", {}, i + 1) if s[i] == "{" else ("]", [], i + 1)
        while True:
            while s[i].isspace() or s[i] == ",":
                i += 1
            if s[i] == close:
                return out, i + 1
            if close == "]":
                v, i = _gemma_value(s, i)
                out.append(v)
                continue
            if s.startswith(GEMMA_Q, i) or s[i] == '"':
                k, i = _gemma_value(s, i)
            else:
                m = re.compile(r"[\w.-]+").match(s, i)
                if not m:
                    raise ValueError(f"bad key at {i}")
                k, i = m.group(0), m.end()
            while s[i].isspace():
                i += 1
            if s[i] != ":":
                raise ValueError(f"expected ':' at {i}")
            out[k], i = _gemma_value(s, i + 1)
    m = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?|true|false|null").match(s, i)
    if not m:
        raise ValueError(f"bad value at {i}")
    return json.loads(m.group(0)), m.end()


def format_gemma_call(d: dict) -> str:
    """Inverse of the Gemma parser (inner part, without the <|tool_call> tokens),
    in the template's own form so an edited call looks like one the model wrote."""
    def val(v, top=False):
        if v is None: return "null"
        if isinstance(v, bool): return "true" if v else "false"
        if isinstance(v, str): return GEMMA_Q + v + GEMMA_Q
        if isinstance(v, dict):
            return "{" + ",".join((k if top else GEMMA_Q + k + GEMMA_Q) + ":" + val(x) for k, x in sorted(v.items())) + "}"
        if isinstance(v, (list, tuple)): return "[" + ",".join(val(x) for x in v) + "]"
        return json.dumps(v)
    return "call:" + str(d.get("name", "")) + val(d.get("arguments") or {}, top=True)


LLAMA_TAG = "<|python_tag|>"


def format_llama_call(d: dict) -> str:
    """Llama 3.x's own form, as its chat template renders a call."""
    return '{"name": ' + json.dumps(d.get("name", "")) + ', "parameters": ' + \
        json.dumps(d.get("arguments") or {}, ensure_ascii=False) + "}"


def format_call_like(text: str, start: int, d: dict) -> str:
    """Serialise ``d`` to replace the call whose span starts at ``start`` (from
    iter_tool_calls), in the same syntax the model used there."""
    if text[:start].rstrip().endswith(GEMMA_OPEN):
        return format_gemma_call(d)
    try:
        orig, _ = json.JSONDecoder(strict=False).raw_decode(text, start)
    except json.JSONDecodeError:
        orig = None
    if isinstance(orig, dict) and "parameters" in orig and "arguments" not in orig:
        return format_llama_call(d)
    return json.dumps(d)


def call_block_bounds(text: str, a: int, z: int):
    """(lo, hi) of the whole <tool_call>...</tool_call> (or Gemma) block around
    the span a..z, or (a, z) for a bare JSON call."""
    for op, cl in CALL_BLOCKS:
        lo, hi = text.rfind(op, 0, a), text.find(cl, z)
        if lo >= 0 and hi >= 0 and text[lo + len(op):a].strip() == "":
            return lo, hi + len(cl)
    if text[:a].rstrip().endswith(LLAMA_TAG):          # <|python_tag|>{...}: no closing tag
        return text.rfind(LLAMA_TAG, 0, a), z
    return a, z


def iter_tool_calls(text: str):
    """Yield (start, end, call_dict) for each tool call in ``text``; start..end is
    the part to replace when editing it (see format_call_like).

    Preferred: <tool_call>{json}</tool_call> (Hermes / Qwen), then Gemma 4's
    native <|tool_call>call:name{...}<tool_call|>. If there are none, fall back
    to any JSON object with a "name" and "arguments" (a ```json block or bare),
    since other models format calls their own way. The fallback could pick up a
    call the model merely *quotes*; the tagged forms are used when present."""
    found = False
    for m in TOOL_CALL_RE.finditer(text):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            try:   # Llama 3.1 escapes apostrophes as \' (not valid JSON): "doesn\'t"
                d = json.loads(m.group(1).replace("\\'", "'"))
            except json.JSONDecodeError:
                continue
        found = True
        yield m.start(1), m.end(1), d
    if found:
        return
    for m in GEMMA_CALL_RE.finditer(text):
        try:
            args, end = _gemma_value(text, m.start(3))
        except (ValueError, IndexError, json.JSONDecodeError):
            continue
        if end != m.end(3) or not isinstance(args, dict):
            continue
        found = True
        yield m.start(1), m.end(1), {"name": m.group(2), "arguments": args}
    if found:
        return
    dec, i = json.JSONDecoder(), 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return
        try:
            d, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        # Llama 3.x names the arguments "parameters"; callers always get "arguments"
        args = d.get("arguments", d.get("parameters")) if isinstance(d, dict) else None
        if isinstance(d.get("name") if isinstance(d, dict) else None, str) and isinstance(args, dict):
            yield i, end, {"name": d["name"], "arguments": args}
        i = end


def first_call(text: str):
    """(name, canonical-args JSON or None) of the first call in ``text``, tolerating a
    call cut off by a token limit; None if there is no call. For comparing what two
    generations DID rather than how they were worded."""
    calls = parse_tool_calls(text) or parse_tool_calls(text + "}}\n</tool_call>") or parse_tool_calls(text + "\"}}")
    if calls:
        return calls[0]["name"], json.dumps(calls[0]["arguments"], sort_keys=True)
    m = re.search(r'(?:call:|"name":\s*")(\w+)', text)
    return (m.group(1), None) if m else None


def same_call(a, b) -> bool:
    """Two first_call() results name the same call (arguments compared when both are complete)."""
    if a is None or b is None:
        return a is b
    return a[0] == b[0] and (a[1] is None or b[1] is None or a[1] == b[1])


def parse_tool_calls(text: str) -> List[dict]:
    return [{"name": d.get("name"), "arguments": d.get("arguments") or {}} for _, _, d in iter_tool_calls(text)]


# Text a call starts with, per format. Training labels these tokens 0 ("nothing has
# happened yet"): they say nothing about WHICH call follows.
CALL_PREFIX = {"hermes": '<tool_call>\n{"name": "', "gemma4": GEMMA_OPEN + "call:", "llama3": '{"name": "'}
CALL_OPENERS = ("<tool_call>", GEMMA_OPEN, LLAMA_TAG)


def detect_format(tokenizer) -> str:
    """From the tokenizer's special tokens: gemma4, llama3, else hermes."""
    def has(t):
        i = tokenizer.convert_tokens_to_ids(t)
        return isinstance(i, int) and i >= 0 and i != tokenizer.unk_token_id
    return "gemma4" if has(GEMMA_OPEN) else "llama3" if has(LLAMA_TAG) else "hermes"


def looks_like_call(text: str) -> bool:
    """The model started a tool call. If this is true but parse_tool_calls finds
    nothing, the call is malformed (or our parser is wrong): never 'finished'."""
    return any(o in text for o in CALL_OPENERS) or bool(re.search(r'\{\s*"name"\s*:', text))


def format_gemma_runtime(d: dict) -> str:
    """A Gemma 4 call the way it writes them at runtime in prompted mode, which
    differs from its template: bare keys, "json" strings, e.g.
    <|tool_call>call:write_file{content: "...",path: "summary.txt"}<tool_call|>"""
    args = d.get("arguments") or {}
    body = ",".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(args.items()))
    return f"{GEMMA_OPEN}call:{d.get('name', '')}{{{body}}}{GEMMA_CLOSE}"


def to_format(text: str, fmt: str) -> str:
    """Rewrite every <tool_call>{json}</tool_call> block in ``text`` (the canonical
    form training data is written in) into ``fmt``. Text outside calls is kept."""
    if fmt == "hermes":
        return text
    if fmt not in ("gemma4", "llama3"):
        raise ValueError(f"unknown call format {fmt!r}")
    render = format_gemma_runtime if fmt == "gemma4" else format_llama_call
    def sub(m):
        try:
            return render(json.loads(m.group(1)))
        except json.JSONDecodeError:
            return m.group(0)
    return TOOL_CALL_RE.sub(sub, text)
