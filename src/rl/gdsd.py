"""Clipped GDSD (Guided Denoiser Self-Distillation) objectives for block-diffusion RLVR.

Per sequence and Monte-Carlo noise draw, given sequence scores S(x0, x_t) = -sum DUO-ELBO
(higher = more likely) evaluated under the EXACT same corruption x_t:

    d        = S_theta(x0, x_t) - S_old(x0, x_t)
    band     = [log(1 - eps_low), log(1 + eps_high)] * (n_tok / clip_len_ref)   # length-normalized
    residual = clamp(d, band) / n_scored
    loss     = mean((residual - psi * A)^2) + beta * KL_k2(S_theta, S_ref)

At inner epoch 0, S_theta == S_old so the gradient is a clean policy gradient using the
block-diffusion DUO-ELBO as the log-likelihood surrogate; later inner epochs (`mu > 1`)
regress score changes onto `psi * A` within the length-normalized trust region.
"""
from __future__ import annotations

import math

import torch


def advantages(
    rewards: torch.Tensor,
    group: int,
    kind: str = "loo",
    scale: bool = False,
) -> torch.Tensor:
    """Compute group-relative advantages `[N]` from `[N]` rewards in groups of size `group`.

    - `loo`: leave-one-out baseline `r_i - mean_{j != i} r_j`.
    - `grpo`: group-mean baseline `r_i - mean_j r_j`.
    """
    r = rewards.view(-1, group).float()
    if kind == "loo":
        if group < 2:
            raise ValueError("LOO advantages require group >= 2")
        a = r - (r.sum(1, keepdim=True) - r) / (group - 1)
    elif kind == "grpo":
        a = r - r.mean(1, keepdim=True)
    else:
        raise ValueError(f"unknown advantage kind {kind!r}")
    if scale:
        a = a / (r.std(1, keepdim=True) + 1e-4)
    return a.reshape(-1)


def gdsd_loss(
    s_theta: torch.Tensor,
    s_old: torch.Tensor,
    adv: torch.Tensor,
    *,
    psi: float,
    n_scored: float,
    eps_low: float,
    eps_high: float,
    n_rows: float,
    s_ref: torch.Tensor | None = None,
    beta: float = 0.0,
    kl_norm: float = 1.0,
    kl_mode: str = "per_token",
    n_tok: torch.Tensor | None = None,
    normalize: str = "none",
    clip_len_ref: float = 200.0,
    row_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped GDSD objective over sequence scores `s_*` `[R, MC]` and advantages `adv` `[R]`.

    Args:
        s_theta: Current policy scores `[R, MC]`.
        s_old: Rollout-policy scores `[R, MC]` (detached, identical noise draws).
        adv: Per-row advantages `[R]`.
        psi: Target score shift per unit advantage.
        n_scored: Global/reference token count denominator when `normalize="none"`.
        eps_low, eps_high: Asymmetric PPO trust-region clip widths (`log(1 - eps_low)`, `log(1 + eps_high)`).
        n_rows: Global row count across DDP ranks.
        s_ref: Frozen reference-policy scores `[R, MC]` for KL anchoring.
        beta: KL regularization weight (e.g. `0.167`).
        kl_norm: Global token normalizer when `kl_mode="batch"`.
        kl_mode: `"per_token"` (Basil-1B default), `"per_token_mean"`, or `"batch"`.
        n_tok: Per-row scored token counts `[R]`.
        normalize: `"none"` (summed score with length-normalized clip) or `"per_token"`.
        clip_len_ref: Reference length for length-normalized clipping (`200.0` in Basil-1B; `0.0` disables scaling).
        row_w: Optional per-row weights `[R]`.
    """
    raw = s_theta - s_old
    lo_s, hi_s = math.log(1.0 - eps_low), math.log(1.0 + eps_high)

    if clip_len_ref > 0.0 and normalize == "none" and n_tok is not None:
        scale = (n_tok.to(raw.dtype) / float(clip_len_ref))[:, None]
        lo: torch.Tensor | float = lo_s * scale
        hi: torch.Tensor | float = hi_s * scale
    else:
        lo, hi = lo_s, hi_s

    if normalize == "per_token":
        if n_tok is None:
            raise ValueError("normalize='per_token' requires n_tok")
        raw = raw / n_tok[:, None]
        residual = raw.clamp(lo_s, hi_s)
    elif normalize == "none":
        if torch.is_tensor(lo):
            residual = torch.maximum(torch.minimum(raw, hi), lo) / n_scored
        else:
            residual = raw.clamp(lo, hi) / n_scored
    else:
        raise ValueError(f"unknown normalize {normalize!r}")

    w = torch.ones_like(adv) if row_w is None else row_w.to(adv.dtype)
    loss = (((residual - psi * adv[:, None]) ** 2) * w[:, None]).sum() / n_rows

    clipped = ((raw.detach() < lo) | (raw.detach() > hi)).float()
    stats: dict[str, float] = {
        "absdiff": float(raw.detach().abs().mean().item()),
        "clipfrac": float(clipped.mean().item()),
    }
    for name, sel in (("pos", adv > 0), ("neg", adv < 0)):
        if bool(sel.any()):
            stats[f"clipfrac_{name}"] = float(clipped[sel].mean().item())

    if beta and s_ref is not None:
        if kl_mode == "per_token":
            if n_tok is None:
                raise ValueError("kl_mode='per_token' requires n_tok")
            kl = ((s_theta - s_ref) ** 2 / (2.0 * n_tok[:, None]) * w[:, None]).sum() / n_rows
            stats["drift_per_tok"] = float(((s_theta - s_ref).detach().abs() / n_tok[:, None]).mean().item())
        elif kl_mode == "per_token_mean":
            if n_tok is None:
                raise ValueError("kl_mode='per_token_mean' requires n_tok")
            d = (s_theta - s_ref) / n_tok[:, None]
            kl = (d ** 2 / 2.0 * w[:, None]).sum() / n_rows
            stats["drift_per_tok"] = float(d.detach().abs().mean().item())
        elif kl_mode == "batch":
            kl = ((s_theta - s_ref) ** 2 / 2.0 * w[:, None]).sum() / kl_norm
        else:
            raise ValueError(f"unknown kl_mode {kl_mode!r}")
        loss = loss + beta * kl
        stats["kl"] = float(kl.detach().item())

    return loss, stats
