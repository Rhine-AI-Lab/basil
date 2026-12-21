"""Zero-dependency LoRA for Basil-1B DiT blocks (no peft dependency).

`LoRALinear` keeps the frozen base weight/bias under their original parameter names and adds
`lora_A` [r, in] and `lora_B` [out, r] (B = 0 at init):
    y = x W^T + b + (alpha / r) * (x A^T) B^T

`merged_state_dict` folds adapters back into the weights (`W + scale * B @ A`) and drops `lora_*`
keys so checkpoints and rollout engines always share the exact same parameter layout.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = ("attn_qkv", "attn_out", "mlp.0", "mlp.2")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank, self.scale = int(rank), float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        return y + self.scale * F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.weight + self.scale * (self.lora_B @ self.lora_A).to(self.weight.dtype)


def apply_lora(
    model: nn.Module,
    rank: int,
    alpha: float,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
) -> list[nn.Parameter]:
    """Freeze `model`, wrap target Linears of every backbone block, and return trainable LoRA parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    params: list[nn.Parameter] = []
    for key, block in model.backbone.layers.items():
        for t in targets:
            parent, name = (block.mlp, t.split(".")[1]) if t.startswith("mlp.") else (block, t)
            child = parent[int(name)] if isinstance(parent, nn.Sequential) else getattr(parent, name)
            if not isinstance(child, nn.Linear):
                raise TypeError(f"layer {key} target {t} is {type(child).__name__}, not nn.Linear")
            wrapped = LoRALinear(child, rank, alpha)
            if isinstance(parent, nn.Sequential):
                parent[int(name)] = wrapped
            else:
                setattr(parent, name, wrapped)
            params += [wrapped.lora_A, wrapped.lora_B]
    return params


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


@torch.no_grad()
def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a state dict under the base checkpoint's parameter names with LoRA adapters folded in."""
    sd = model.state_dict()
    merged = {
        k.replace("._checkpoint_wrapped_module", ""): v
        for k, v in sd.items()
        if ".lora_A" not in k and ".lora_B" not in k
    }
    for name, m in lora_modules(model):
        key = name.replace("._checkpoint_wrapped_module", "") + ".weight"
        if key not in merged:
            raise KeyError(f"merged key {key} missing from state dict")
        merged[key] = m.merged_weight()
    return merged
