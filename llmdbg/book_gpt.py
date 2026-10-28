"""The GPT-2 model from *Build a Large Language Model (From Scratch)* (Sebastian Raschka), chapters 4-5,
written out in the book's structure and names so the same file serves dellm and SeeSuite (RESEARCH 5d, M1).

Plain PyTorch, no dellm imports. Submodule names follow the book exactly (``tok_emb``, ``pos_emb``,
``trf_blocks``, ``att.W_query``/``W_key``/``W_value``/``out_proj``, ``ff.layers``, ``norm1``/``norm2``
with ``scale``/``shift``, ``final_norm``, ``out_head``): dellm's adapter finds the blocks at ``trf_blocks``
and a checkpoint saved from either project loads in the other.

``load_hf_gpt2_weights`` maps OpenAI's GPT-2 weights, as published on Hugging Face (``gpt2``), into these
names. The book loads the same weights from OpenAI's TensorFlow files; the HF copy is the easier download
and lets us cross-check every activation against HF's own implementation (scripts/book_gpt_check.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn

GPT_CONFIG_124M = {
    "vocab_size": 50257,     # GPT-2 BPE vocabulary (tiktoken "gpt2")
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,       # the book trains from scratch without it; OpenAI's weights have it (see below)
}

# OpenAI's released GPT-2 sizes (book chapter 5). The pretrained weights use qkv_bias=True.
MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
HF_IDS = {"gpt2-small (124M)": "gpt2", "gpt2-medium (355M)": "gpt2-medium",
          "gpt2-large (774M)": "gpt2-large", "gpt2-xl (1558M)": "gpt2-xl"}


def pretrained_config(size: str = "gpt2-small (124M)") -> dict:
    return {**GPT_CONFIG_124M, **MODEL_CONFIGS[size], "context_length": 1024, "qkv_bias": True}


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """The tanh approximation GPT-2 was trained with."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], context_length=cfg["context_length"],
                                      num_heads=cfg["n_heads"], dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Greedy decoding, as in the book (chapter 4). dellm's generation must match this token for token."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


# ── weights ────────────────────────────────────────────────────────────────────────────────────────
def _assign(param: torch.Tensor, value: torch.Tensor) -> nn.Parameter:
    if param.shape != value.shape:
        raise ValueError(f"shape mismatch: model {tuple(param.shape)} vs weights {tuple(value.shape)}")
    return nn.Parameter(value.detach().clone().to(param.dtype))


@torch.no_grad()
def load_hf_gpt2_weights(gpt: GPTModel, sd: dict) -> GPTModel:
    """Copy a Hugging Face GPT-2 state dict (``GPT2LMHeadModel.state_dict()`` or ``GPT2Model``'s) into ``gpt``.

    HF stores GPT-2's projections as Conv1D, weight shape [in, out]: they're transposed into nn.Linear's
    [out, in]. The fused ``c_attn`` (query, key, value) is split in three. The output head is tied to the
    token embedding, as in GPT-2."""
    p = "transformer." if any(k.startswith("transformer.") for k in sd) else ""
    gpt.tok_emb.weight = _assign(gpt.tok_emb.weight, sd[f"{p}wte.weight"])
    gpt.pos_emb.weight = _assign(gpt.pos_emb.weight, sd[f"{p}wpe.weight"])
    for i, blk in enumerate(gpt.trf_blocks):
        h = f"{p}h.{i}."
        qw, kw, vw = torch.chunk(sd[h + "attn.c_attn.weight"], 3, dim=-1)
        qb, kb, vb = torch.chunk(sd[h + "attn.c_attn.bias"], 3, dim=-1)
        blk.att.W_query.weight = _assign(blk.att.W_query.weight, qw.T)
        blk.att.W_key.weight = _assign(blk.att.W_key.weight, kw.T)
        blk.att.W_value.weight = _assign(blk.att.W_value.weight, vw.T)
        if blk.att.W_query.bias is None:
            raise ValueError("pretrained GPT-2 weights need qkv_bias=True (use pretrained_config())")
        blk.att.W_query.bias = _assign(blk.att.W_query.bias, qb)
        blk.att.W_key.bias = _assign(blk.att.W_key.bias, kb)
        blk.att.W_value.bias = _assign(blk.att.W_value.bias, vb)
        blk.att.out_proj.weight = _assign(blk.att.out_proj.weight, sd[h + "attn.c_proj.weight"].T)
        blk.att.out_proj.bias = _assign(blk.att.out_proj.bias, sd[h + "attn.c_proj.bias"])
        blk.ff.layers[0].weight = _assign(blk.ff.layers[0].weight, sd[h + "mlp.c_fc.weight"].T)
        blk.ff.layers[0].bias = _assign(blk.ff.layers[0].bias, sd[h + "mlp.c_fc.bias"])
        blk.ff.layers[2].weight = _assign(blk.ff.layers[2].weight, sd[h + "mlp.c_proj.weight"].T)
        blk.ff.layers[2].bias = _assign(blk.ff.layers[2].bias, sd[h + "mlp.c_proj.bias"])
        blk.norm1.scale = _assign(blk.norm1.scale, sd[h + "ln_1.weight"])
        blk.norm1.shift = _assign(blk.norm1.shift, sd[h + "ln_1.bias"])
        blk.norm2.scale = _assign(blk.norm2.scale, sd[h + "ln_2.weight"])
        blk.norm2.shift = _assign(blk.norm2.shift, sd[h + "ln_2.bias"])
    gpt.final_norm.scale = _assign(gpt.final_norm.scale, sd[f"{p}ln_f.weight"])
    gpt.final_norm.shift = _assign(gpt.final_norm.shift, sd[f"{p}ln_f.bias"])
    gpt.out_head.weight = _assign(gpt.out_head.weight, sd[f"{p}wte.weight"])
    return gpt


def load_pretrained(size: str = "gpt2-small (124M)", drop_rate: float = 0.0) -> GPTModel:
    """GPTModel with OpenAI's GPT-2 weights (downloaded from Hugging Face on first use)."""
    from transformers import GPT2LMHeadModel
    cfg = {**pretrained_config(size), "drop_rate": drop_rate}
    hf = GPT2LMHeadModel.from_pretrained(HF_IDS[size])
    gpt = load_hf_gpt2_weights(GPTModel(cfg), hf.state_dict())
    del hf
    return gpt.eval()
