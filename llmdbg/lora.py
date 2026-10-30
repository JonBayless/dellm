"""Minimal LoRA (2026-10-30, M2b): low-rank adapters on chosen linear layers, so an 8B model loaded in 4-bit
(bitsandbytes) can be fine-tuned on the 16 GB WSL card. Written in-repo to avoid another pinned dependency.

y = base(x) + (x A^T B^T) * alpha / r, with B zero-initialised so the wrapped model starts identical to the base.
Only A and B train; they're kept in float32 and saved on their own (a few MB).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List

import torch
from torch import nn

LLAMA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        dev = next(base.parameters()).device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + ((x.to(torch.float32) @ self.lora_A.T @ self.lora_B.T) * self.scale).to(y.dtype)


def add_lora(model: nn.Module, targets: Iterable[str] = LLAMA_TARGETS, r: int = 16, alpha: float = 32.0) -> List[str]:
    """Freeze the model and wrap every submodule whose own name is in ``targets``. Returns the wrapped names."""
    for p in model.parameters():
        p.requires_grad_(False)
    targets, wrapped = set(targets), []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and not isinstance(child, LoRALinear) and hasattr(child, "in_features"):
                setattr(mod, child_name, LoRALinear(child, r, alpha))
                wrapped.append(f"{name}.{child_name}" if name else child_name)
    return wrapped


def lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    missing = [k for k in state if k not in model.state_dict()]
    assert not missing, f"LoRA keys not in model (wrap it with add_lora first): {missing[:3]}"
    model.load_state_dict(state, strict=False)
