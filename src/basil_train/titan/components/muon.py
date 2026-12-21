"""Muon for hidden weight matrices, AdamW for everything else, in one optimizer.

Muon (Keller Jordan, 2024) replaces a matrix's momentum update with its nearest
semi-orthogonal matrix, found by a few Newton-Schulz iterations. It is defined
for 2-D weights only, so embeddings, the output head, norms and biases stay on
AdamW -- the usual split, and the one `split_muon_params` makes.

Two things make this differ from the `muon` package this repo used to import:

* FSDP. A weight sharded by FSDP arrives here as a DTensor holding one row
  block per rank. Orthogonalizing each block on its own is not the same as
  orthogonalizing the matrix -- it is a different, wrong update -- so a sharded
  update is gathered to the full matrix, orthogonalized, and sliced back to this
  rank's block. Every rank computes the same full result, which costs one
  all-gather per matrix and some duplicated Newton-Schulz work: small next to a
  training step at this model size. Replicated (DDP) or plain tensors take no
  such detour.
* One optimizer. `OptimizersContainer` pairs each model part with exactly one
  optimizer for distributed checkpointing, so the AdamW half lives in the same
  object as a second kind of param group rather than in a second optimizer.

The AdamW half is one `torch._foreach_*` update per param group, on each
tensor's local shard: the update is elementwise, so a shard updates exactly as
its slice of the full tensor would.

Weight decay is decoupled (`p *= 1 - lr * wd`) and per group, so
`build_muon_param_groups` can leave 1-D parameters and the embedding table
undecayed while every matrix keeps it.

The learning-rate rule is `adjust_lr`:

* "match_rms_adamw" (default): scale the orthogonalized update by
  0.2 * sqrt(max(rows, cols)), which gives it the RMS of a typical AdamW update
  (Liu et al. 2025, "Muon is Scalable for LLM Training"). The same learning
  rate and weight decay then work for both halves, so switching an AdamW run to
  Muon does not need a second learning rate.
* "original": Keller Jordan's max(1, rows / cols) ** 0.5, which expects a Muon
  learning rate around 0.02 -- set `muon_lr` for it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, distribute_tensor

# Quintic Newton-Schulz coefficients from the Muon reference implementation,
# tuned to push singular values into [0.7, 1.3] in five steps.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalize a 2-D matrix (U S V^T -> U V^T), in bf16."""
    assert g.ndim == 2, f"Muon needs a 2-D update, got shape {tuple(g.shape)}"
    a, b, c = _NS_COEFFS
    x = g.bfloat16()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if transposed else x


def is_embedding(name: str) -> bool:
    return any("embed" in part for part in name.split("."))


def decays(name: str, param: torch.Tensor, weight_decay_1d: bool) -> bool:
    """Whether `param` takes weight decay: every matrix but the embedding.

    1-D parameters -- norm gains, biases, `loophole_norm`, the `DiagonalWrite`
    gate and rate -- and the token table are left undecayed unless
    `weight_decay_1d`. Decaying the zero-initialized `loophole_norm` toward
    zero, or a gate toward a fixed opening, is a prior nobody asked for.
    """
    if weight_decay_1d:
        return True
    return param.ndim >= 2 and not is_embedding(name)


def split_muon_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(Muon params, AdamW params): hidden 2-D matrices vs everything else.

    Excluded from Muon even though 2-D: the token embedding (a lookup table,
    not a linear map) and the output head -- Muon's orthogonalization is meant
    for hidden transforms, and both of those are standardly left to AdamW.
    `output` is matched as a whole name component, so `attn_out` is not caught.
    """
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head_or_embedding = "output" in name.split(".") or is_embedding(name)
        (muon if p.ndim == 2 and not head_or_embedding else adamw).append(p)
    return muon, adamw


class MuonWithAdamW(torch.optim.Optimizer):
    """Param groups with `use_muon=True` step as Muon, the rest as AdamW."""

    def __init__(
        self,
        param_groups: Iterable[dict],
        *,
        lr: float,
        weight_decay: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr: str = "match_rms_adamw",
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        if adjust_lr not in ("match_rms_adamw", "original"):
            raise ValueError(f"adjust_lr must be match_rms_adamw or original, got {adjust_lr!r}")
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, adjust_lr=adjust_lr, betas=betas, eps=eps,
            use_muon=False, split_rows=1,
        )
        super().__init__(param_groups, defaults)
        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.ndim != 2:
                        raise ValueError(
                            f"Muon param group holds a {p.ndim}-D tensor of shape "
                            f"{tuple(p.shape)}; only 2-D matrices can be orthogonalized"
                        )
                    if p.shape[0] % group["split_rows"]:
                        raise ValueError(
                            f"split_rows={group['split_rows']} does not divide the "
                            f"{p.shape[0]} rows of a {tuple(p.shape)} matrix"
                        )
        # Opt-in timing (`timing = True` for one step): wall time of the
        # Newton-Schulz work in that step, in ms. Off by default; measuring it
        # synchronizes the device around every orthogonalization.
        self.timing = False
        self.last_ns_ms = 0.0

    def orthogonalized_shapes(self) -> list[tuple[int, int]]:
        """The matrices Newton-Schulz actually sees, one entry per block."""
        shapes = []
        for group in self.param_groups:
            if group["use_muon"]:
                k = group["split_rows"]
                for p in group["params"]:
                    shapes += [(p.shape[0] // k, p.shape[1])] * k
        return shapes

    @staticmethod
    def _scale(rows: int, cols: int, rule: str) -> float:
        if rule == "match_rms_adamw":
            return 0.2 * math.sqrt(max(rows, cols))
        return max(1.0, rows / cols) ** 0.5

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.last_ns_ms = 0.0
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _orthogonalize(self, full: torch.Tensor, group: dict) -> torch.Tensor:
        """Newton-Schulz on `full`, or on each of its `split_rows` row blocks.

        A fused matrix whose rows stack independent maps -- attn_qkv is
        [Q; K; V] -- can be orthogonalized per block: each block gets its own
        orthogonalization and its own `adjust_lr` scale from its own shape, as
        if it were a separate parameter. The parameter, its momentum and the
        forward pass stay fused.
        """
        k = group["split_rows"]
        blocks = full.chunk(k, dim=0) if k > 1 else (full,)
        out = []
        for block in blocks:
            ortho = zeropower_via_newtonschulz(block, group["ns_steps"])
            out.append(ortho * self._scale(block.size(0), block.size(1), group["adjust_lr"]))
        return torch.cat(out, dim=0) if k > 1 else out[0]

    def _muon_step(self, group: dict) -> None:
        lr, wd, beta = group["lr"], group["weight_decay"], group["momentum"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            buf = state["momentum_buffer"]
            # Elementwise, so a sharded buffer updates correctly in place.
            buf.lerp_(grad, 1 - beta)
            update = grad.lerp(buf, beta) if group["nesterov"] else buf.clone()
            full = update.full_tensor() if isinstance(update, DTensor) else update
            if self.timing:
                torch.cuda.synchronize()
                start = time.perf_counter()
            ortho = self._orthogonalize(full, group).to(p.dtype)
            if self.timing:
                torch.cuda.synchronize()
                self.last_ns_ms += (time.perf_counter() - start) * 1e3
            if isinstance(p, DTensor):
                # Every rank holds the same full result; slice out this rank's
                # shard without communication.
                ortho = distribute_tensor(
                    ortho, p.device_mesh, p.placements, src_data_rank=None
                )
            if wd:
                p.mul_(1 - lr * wd)
            p.add_(ortho, alpha=-lr)

    def _adamw_step(self, group: dict) -> None:
        """AdamW over the whole group in a handful of foreach kernels.

        The arithmetic is the per-parameter loop's, op for op: `lerp` for the
        first moment, `mul` + `addcmul` for the second, `sqrt / sqrt(bias2) +
        eps` for the denominator, then decoupled decay and `addcdiv`. Bias
        corrections are per tensor (a parameter that skipped a step keeps its
        own count), computed from CPU step counters, so nothing syncs.
        """
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        beta1, beta2 = group["betas"]
        params, grads, exp_avgs, exp_avg_sqs, steps = [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "step" not in state:
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            params.append(_local(p))
            grads.append(_local(p.grad))
            exp_avgs.append(_local(state["exp_avg"]))
            exp_avg_sqs.append(_local(state["exp_avg_sq"]))
            steps.append(float(state["step"]))
        if not params:
            return
        bias1 = [1 - beta1 ** step for step in steps]
        bias2_sqrt = [math.sqrt(1 - beta2 ** step) for step in steps]

        torch._foreach_lerp_(exp_avgs, grads, 1 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1 - beta2)
        denom = torch._foreach_sqrt(exp_avg_sqs)
        torch._foreach_div_(denom, bias2_sqrt)
        torch._foreach_add_(denom, eps)
        if wd:
            torch._foreach_mul_(params, 1 - lr * wd)
        torch._foreach_addcdiv_(params, exp_avgs, denom, [-lr / b for b in bias1])


def _local(t: torch.Tensor) -> torch.Tensor:
    """This rank's shard of a DTensor (a view, so in-place updates land)."""
    return t.to_local() if isinstance(t, DTensor) else t
