"""dellm's view of the book's GPTModel (llmdbg/book_gpt.py): RESEARCH 5d, step M1.

``BookGPTLoaded`` gives the debugger the same interface as ``LoadedModel`` (model, tokenizer, chat_ids,
stop_ids, n_layers, read_activations/read_continuations), so probes, breakpoints, ablation and replay run
unchanged on a model we built ourselves. Three gaps between the book's model and an HF one are bridged:

  * No KV cache. The book re-runs the whole (context-cropped) sequence each step; so does ``_DellmView``,
    behind a cache-shaped object. At 124M that's cheap, and it keeps generation identical to the book's
    ``generate_text_simple`` (tested token for token).
  * No chat template and no tools: a 124M base model can't run an agent. ``chat_ids`` is plain text: the
    messages' contents joined, nothing added, so a one-message prompt is exactly the book's input.
  * tiktoken instead of an HF tokenizer: ``TiktokenTokenizer`` provides the calls dellm makes
    (``__call__`` with offsets, ``decode``, ``convert_tokens_to_ids``).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional, Union

import torch
import torch.nn as nn

from .book_gpt import GPTModel, load_pretrained
from .model import LoadedModel, pick_device


class TiktokenTokenizer:
    """The subset of the HF tokenizer API dellm uses, over tiktoken's GPT-2 encoding."""

    def __init__(self, name: str = "gpt2"):
        import tiktoken
        self.enc = tiktoken.get_encoding(name)
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = self.enc.eot_token        # 50256
        self.unk_token_id = None
        self.chat_template = None

    def encode(self, text: str) -> List[int]:
        return self.enc.encode(text, allowed_special={self.eos_token})

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False,
                 return_tensors: Optional[str] = None):
        ids = self.encode(text)
        out = SimpleNamespace(input_ids=ids)
        if return_offsets_mapping:
            # tiktoken gives each token's start offset; a token ends where the next one starts
            _, starts = self.enc.decode_with_offsets(ids)
            ends = starts[1:] + [len(text)]
            out.offset_mapping = list(zip(starts, ends))
        if return_tensors == "pt":
            out.input_ids = torch.tensor([ids])
        return out

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        ids = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        if skip_special_tokens:
            ids = [i for i in ids if i != self.eos_token_id]
        return self.enc.decode(ids)

    def convert_tokens_to_ids(self, token: str):
        return self.eos_token_id if token == self.eos_token else None

    def convert_ids_to_tokens(self, ids):
        return [self.enc.decode([i]) for i in ids]


class _FullSeqCache:
    """Stands in for an HF KV cache: it keeps the token ids seen so far, not keys and values."""

    def __init__(self, ids: torch.Tensor):
        self.ids = ids

    def get_seq_length(self) -> int:
        return self.ids.shape[1]

    def crop(self, n: int) -> None:
        # HF semantics: negative n removes that many tokens from the end, positive keeps the first n
        self.ids = self.ids[:, :n] if n >= 0 else self.ids[:, :self.ids.shape[1] + n]


class _DellmView(nn.Module):
    """Wraps a GPTModel with the call signature dellm's generation loop uses:
    ``model(new_ids, past_key_values=cache, use_cache=True) -> .logits, .past_key_values``.
    Each call re-runs the full sequence (cropped to the context window, like ``generate_text_simple``);
    the forward hooks on ``trf_blocks`` therefore see every position, and the last one is the new token."""

    def __init__(self, gpt: GPTModel, context_length: int):
        super().__init__()
        self.gpt = gpt
        self.context_length = context_length

    @property
    def trf_blocks(self):
        return self.gpt.trf_blocks

    def forward(self, input_ids, past_key_values: Optional[_FullSeqCache] = None, use_cache: bool = False, **_):
        ids = input_ids if past_key_values is None else torch.cat([past_key_values.ids, input_ids], dim=1)
        logits = self.gpt(ids[:, -self.context_length:])
        return SimpleNamespace(logits=logits, past_key_values=_FullSeqCache(ids) if use_cache else None)


class BookGPTLoaded(LoadedModel):
    """``source``: "gpt2" (OpenAI's 124M weights via HF), another size key from book_gpt.HF_IDS's values,
    a path to a state dict saved from GPTModel (needs ``cfg``), or a GPTModel instance (needs ``cfg``)."""

    def __init__(self, source: Union[str, GPTModel] = "gpt2", cfg: Optional[dict] = None,
                 device: Optional[str] = None, name: Optional[str] = None, stop_at_eos: bool = True):
        from .book_gpt import HF_IDS, pretrained_config
        sizes = {v: k for k, v in HF_IDS.items()}
        if isinstance(source, GPTModel):
            if cfg is None:
                raise ValueError("pass the GPTModel's cfg")
            gpt = source
        elif source in sizes:
            cfg = pretrained_config(sizes[source])
            gpt = load_pretrained(sizes[source])
        else:
            if cfg is None:
                raise ValueError("loading a state dict needs its cfg")
            gpt = GPTModel(cfg)
            gpt.load_state_dict(torch.load(source, map_location="cpu"))
        self.name = name or (f"book-{source}" if isinstance(source, str) else "book-gpt")
        self.cfg = cfg
        self.device = device or pick_device()
        self.dtype = torch.float32          # the book's model is fp32; at 124M there's no need for less
        self.quantize = None
        self.tokenizer = TiktokenTokenizer()
        self.model = _DellmView(gpt.to(self.device), cfg["context_length"]).eval()
        self.n_layers = len(gpt.trf_blocks)
        self.hidden = cfg["emb_dim"]
        self.tool_mode = "plain"
        self.call_format = None
        self.stop_ids = {self.tokenizer.eos_token_id} if stop_at_eos else set()

    def chat_ids(self, messages, tools=None, add_generation_prompt=True) -> torch.Tensor:
        if tools:
            raise ValueError(f"{self.name} is a plain-text model: it has no chat template and can't call tools")
        text = "\n\n".join(m["content"] for m in messages if m.get("content"))
        return torch.tensor([self.tokenizer.encode(text)], device=self.device)
