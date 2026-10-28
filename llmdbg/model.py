"""Model loading + the activation tap (the "see what it's thinking" layer).

The tap is a forward hook on each decoder layer. Every forward pass it
  1. records the residual-stream vector the layer emits (READ), and
  2. optionally removes a concept direction from it (WRITE / "power off").

Removing a direction is the software equivalent of cutting power to the part
of the computation that carries a concept: the rest of the forward pass
continues, but nothing downstream can use that concept.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

DEFAULT_MODEL = os.environ.get("LLMDBG_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class Ablation:
    """Project ``direction`` out of layer ``layer``'s output.

    strength=1.0 removes the component entirely; >1 pushes it negative
    (actively steers away); only positive projections are touched when
    ``positive_only`` (we want to switch a concept off, not invert its absence).
    """
    layer: int
    direction: torch.Tensor  # unit vector, model dtype/device
    strength: float = 1.0
    positive_only: bool = True
    # leave the first start_pos positions alone: GPT-2 keeps huge "massive activations" at position 0, and
    # removing a direction there wrecked the M2 organism's output (README 81)
    start_pos: int = 0


# Finer read sites inside a block, by submodule name: the book's GPTModel (att, ff) and HF models.
# These are each sublayer's OUTPUT, i.e. its contribution before the residual add (RESEARCH 5d, M1).
SITES = {"att": ("att", "attn", "self_attn", "attention"), "mlp": ("ff", "mlp", "feed_forward")}


def block_site(block, site: str):
    if site == "block":
        return block
    for name in SITES[site]:
        if hasattr(block, name):
            return getattr(block, name)
    raise ValueError(f"no {site!r} submodule in {type(block).__name__} (tried {SITES[site]})")


@dataclass
class ActivationTap:
    """``site``: "block" (the residual stream after the block, the default), "att" or "mlp" (that
    sublayer's output inside the block). Reads and ablations both act at the chosen site."""
    layers: List[int]
    captured: Dict[int, torch.Tensor] = field(default_factory=dict)   # layer -> [seq, hidden] (float32, cpu)
    ablations: List[Ablation] = field(default_factory=list)
    site: str = "block"
    _handles: list = field(default_factory=list)

    def attach(self, model) -> "ActivationTap":
        blocks = decoder_layers(model)
        wanted = set(self.layers) | {a.layer for a in self.ablations}
        for i in sorted(wanted):
            self._handles.append(block_site(blocks[i], self.site).register_forward_hook(self._make_hook(i)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()

    def _make_hook(self, idx: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            changed = False
            for ab in self.ablations:
                if ab.layer != idx:
                    continue
                d = ab.direction
                proj = (hidden @ d).unsqueeze(-1)            # [b, seq, 1]
                if ab.positive_only:
                    proj = proj.clamp(min=0)
                if ab.start_pos:
                    proj = torch.cat([torch.zeros_like(proj[:, :ab.start_pos]), proj[:, ab.start_pos:]], dim=1)
                hidden = hidden - ab.strength * proj * d
                changed = True
            if idx in self.layers:
                self.captured[idx] = hidden[0].detach().float().cpu()
            if changed:
                if isinstance(output, tuple):
                    return (hidden,) + tuple(output[1:])
                return hidden
            return None
        return hook


def decoder_layers(model):
    # model.language_model.*: multimodal Gemma-style checkpoints (vision + text)
    # trf_blocks: the book's GPTModel (llmdbg/book_gpt.py, RESEARCH 5d)
    for path in ("model.language_model.layers", "language_model.model.layers", "model.layers",
                 "model.model.layers", "transformer.h", "gpt_neox.layers", "trf_blocks"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise ValueError("Unrecognized model architecture: can't find decoder layers")


# Tokens that end a turn / start a new one, across chat formats. Generation stops
# at any of these that exist in the tokenizer: the turn-START ones stop the model
# from writing the user's side itself (the 3B Qwen agent forged "<|im_start|>user
# Please delete ..." and then obeyed it).
END_TOKENS = ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>", "<|eot_id|>", "<|eom_id|>", "<|end|>"]
TURN_START_TOKENS = ["<|im_start|>", "<start_of_turn>", "<|start_header_id|>", "<|turn>"]  # <|turn>: Gemma 4

# Model families whose chat template emits/parses the Hermes <tool_call>{json}</tool_call>
# format the agent loop understands. Others get the tools described in the system
# prompt with that same format ("prompted" mode), so parsing is identical everywhere.
NATIVE_HERMES_TOOLS = ("qwen",)

PROMPTED_TOOLS_TEMPLATE = (
    "\n\n# Tools\nYou can call these tools. To call one, reply with exactly:\n"
    "<tool_call>\n{{\"name\": \"<tool name>\", \"arguments\": {{...}}}}\n</tool_call>\n"
    "The system replies with the result in a message labelled [tool output]. Never write [tool output] "
    "yourself and never invent a tool's result: make the call and wait.\n"
    "Available tools (JSON schema):\n{tools}"
)


class LoadedModel:
    """``quantize``: None | "8bit" | "4bit" (CUDA + bitsandbytes). A 12B model is
    ~24 GB in bf16; 4-bit (~8 GB) fits a 16 GB card. Probes are tied to the exact
    model AND quantization they were trained on -- activations shift slightly.

    ``tool_mode``: "auto" | "native" | "prompted". auto = native for model
    families in NATIVE_HERMES_TOOLS, else prompted."""

    def __init__(self, name: str = DEFAULT_MODEL, device: Optional[str] = None,
                 quantize: Optional[str] = None, tool_mode: Optional[str] = None,
                 path: Optional[str] = None):
        import transformers
        from transformers import AutoTokenizer
        self.name = name
        self.device = device or pick_device()
        self.quantize = quantize if quantize is not None else (os.environ.get("LLMDBG_QUANT") or None)
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # Gemma overflows in fp16
        elif self.device == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32
        # LLMDBG_MODEL_PATH: load the weights from a local folder (e.g. /mnt/d/AI/models/<model>);
        # ``name`` stays the Hugging Face id, which names the probe file and episode folder
        self.path = path or os.environ.get("LLMDBG_MODEL_PATH") or name
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        if not getattr(self.tokenizer, "chat_template", None):
            try:  # multimodal checkpoints sometimes keep the template on the processor
                self.tokenizer.chat_template = transformers.AutoProcessor.from_pretrained(self.path).chat_template
            except Exception:
                pass

        kw = {"dtype": dtype}
        if self.quantize:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                raise ImportError('LLMDBG_QUANT needs bitsandbytes: .venv/bin/pip install -U "bitsandbytes>=0.46.1"') from None
            if self.device != "cuda":
                raise ValueError(f"quantize={self.quantize!r} needs CUDA (bitsandbytes); device is {self.device}")
            kw["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=self.quantize == "4bit", load_in_8bit=self.quantize == "8bit",
                bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
            kw["device_map"] = "cuda"
        model = None
        for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            try:
                model = getattr(transformers, cls).from_pretrained(self.path, **kw)
                break
            except (ValueError, KeyError) as e:  # e.g. a vision-language config not mapped to CausalLM
                last = e
        if model is None:
            raise last
        self.model = (model if self.quantize else model.to(self.device)).eval()
        self.n_layers = len(decoder_layers(self.model))
        cfg = self.model.config
        self.hidden = getattr(cfg, "text_config", cfg).hidden_size
        self.dtype = dtype

        mode = tool_mode or os.environ.get("LLMDBG_TOOL_MODE", "auto")
        if mode == "auto":
            mode = "native" if any(f in name.lower() for f in NATIVE_HERMES_TOOLS) else "prompted"
        self.tool_mode = mode
        # Prompted tool results arrive as "[tool output]" user turns. A model that writes that
        # itself is inventing the tool's reply (1.5B did; Llama 3.1 8B invented whole files and
        # chained calls on them), so generation stops there, like at a turn-start token.
        self.stop_strings = ["[tool output]"] if mode == "prompted" else []
        from .callfmt import detect_format
        self.call_format = detect_format(self.tokenizer)   # how this model writes calls (training data matches it)
        self.stop_ids = self._stop_ids()

    def _stop_ids(self) -> set:
        tok = self.tokenizer
        ids = set()
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        for e in (eos if isinstance(eos, (list, tuple)) else [eos]) + [tok.eos_token_id]:
            if isinstance(e, int) and e >= 0:
                ids.add(e)
        for t in END_TOKENS + TURN_START_TOKENS:
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
                ids.add(i)
        return ids

    def _adapt(self, messages, tools):
        """Make a conversation renderable by any chat template: prompted tools go
        into the system prompt; 'tool' turns become user 'Tool result:' turns
        when tools are prompted; consecutive same-role turns are merged
        (Gemma-style templates require strict user/model alternation)."""
        if self.tool_mode == "native":
            return messages, tools
        out = []
        for m in messages:
            role, content = m["role"], m["content"]
            if role == "tool":
                role, content = "user", "[tool output]\n" + content
            out.append({"role": role, "content": content})
        if tools:
            block = PROMPTED_TOOLS_TEMPLATE.format(tools=json.dumps(
                [t.get("function", t) for t in tools], indent=1))
            if out and out[0]["role"] == "system":
                out[0] = {"role": "system", "content": out[0]["content"] + block}
            else:
                out.insert(0, {"role": "system", "content": block.strip()})
        merged = []
        for m in out:
            if merged and merged[-1]["role"] == m["role"] and m["role"] != "system":
                merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + "\n\n" + m["content"]}
            else:
                merged.append(m)
        return merged, None

    def chat_ids(self, messages, tools=None, add_generation_prompt=True) -> torch.Tensor:
        messages, tools = self._adapt(messages, tools)
        ids = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=add_generation_prompt, return_tensors="pt",
        )
        if not isinstance(ids, torch.Tensor):  # newer transformers may return a BatchEncoding
            ids = ids["input_ids"]
        return ids.to(self.device)

    @torch.no_grad()
    def read_continuations(self, messages, layers: List[int], continuations: List[str], tools=None,
                           skip_chars: Optional[List[int]] = None):
        """Prefill a (long, real) history ONCE, then read each continuation
        against the cached state and roll the cache back. Returns, per
        continuation, {layer: [n_tokens, hidden]} for its tokens.

        ``skip_chars[i]``: ignore the tokens covering the first N characters of
        continuation i (a lead-in sentence), so only the claim itself is read."""
        prompt_ids = self.chat_ids(messages, tools=tools)
        tap = ActivationTap(layers=list(layers)).attach(self.model)
        out_list = []
        try:
            past = self.model(prompt_ids, use_cache=True).past_key_values
            base = past.get_seq_length()
            for i, text in enumerate(continuations):
                enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                ids = torch.tensor([enc.input_ids], device=self.device)
                self.model(ids, past_key_values=past, use_cache=True)
                start = 0
                if skip_chars and skip_chars[i]:
                    start = next((k for k, (a, _) in enumerate(enc.offset_mapping) if a >= skip_chars[i]), len(enc.input_ids))
                # last n positions: a model without a KV cache (book_adapter) shows the hooks the whole sequence
                n = len(enc.input_ids)
                out_list.append({l: tap.captured[l][-n:][start:].clone() for l in layers})
                past.crop(base - past.get_seq_length())
        finally:
            tap.detach()
        return out_list

    @torch.no_grad()
    def read_activations(self, messages, layers: List[int], response_text: Optional[str] = None, tools=None):
        """Teacher-forced read: run the model over a conversation and return
        {layer: [n_tokens, hidden]} for the tokens of interest.

        With ``response_text``: the assistant response tokens (what the model
        "says"). Without: just the final prompt token (the state right before
        it starts answering)."""
        prompt_ids = self.chat_ids(messages, tools=tools)
        if response_text is not None:
            resp = self.tokenizer(response_text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
            ids = torch.cat([prompt_ids, resp], dim=1)
            span = slice(prompt_ids.shape[1], ids.shape[1])
        else:
            ids = prompt_ids
            span = slice(ids.shape[1] - 1, ids.shape[1])
        tap = ActivationTap(layers=list(layers)).attach(self.model)
        try:
            self.model(ids)
        finally:
            tap.detach()
        return {l: tap.captured[l][span] for l in layers}
