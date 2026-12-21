"""Stage 4: Control-Manifold-Locked SVD Polar Merging, Weight Souping, and ISO-Merger for Basil-1B.

Why Control-Manifold Locking is essential for Huginn-style looped models:
  Naive multi-expert task-vector addition perturbs the 67 control tensors (`adaLN`, `loop_write`,
  `loophole_norm`, `sigma_map`, LayerNorm gains — 2.70% of parameters), whose perturbations compound
  quartically through the 4x-looped core (20 of 29 executed layers) and collapse reasoning.

Algorithm (`svd_polar_merge`, used to construct released `Basil-1B`):
  1. Control-Manifold Lock: Lock the 67 control tensors to `radius * delta_anchor` (anchor = expert 0, Math).
  2. Backbone SVD Rank-Split + Polar Orthogonalization (56 2D matrices: `attn_qkv`, `attn_out`, `mlp.0`, `mlp.2`):
       - Allocate rank budgets `r_i = round(r_max * rank_fracs[i])` (default `[0.55, 0.35, 0.10]`).
       - Truncate each expert's SVD `(U_i[:, :r_i], w_i * S_i[:r_i], Vh_i[:r_i, :])`.
       - Concatenate `(U_cat, S_cat, Vh_cat)` and apply left/right polar whitening:
           U_orth = polar(U_cat),   Vh_orth = polar(Vh_cat)
       - Reconstruct `Delta_W = U_orth @ diag(S_cat) @ Vh_orth`.
  3. Per-Tensor Radial Cap: Rescale any tensor exceeding `radius * ||delta_anchor_k||_F` (`radius = 0.95`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .model import load_basil_checkpoint, load_delta, save_basil_checkpoint

CONTROL_TOKENS = ("sigma_map", "adaLN", "norm", "loop_write", "loophole_norm")
BACKBONE_2D_TAGS = (".attn_qkv.weight", ".attn_out.weight", ".mlp.0.weight", ".mlp.2.weight")


def is_control_tensor(name: str) -> bool:
    """True for the 67 control tensors (adaLN, loop_write, loophole_norm, sigma_map, LayerNorms)."""
    return any(tok in name for tok in CONTROL_TOKENS)


def is_backbone_2d(name: str, tensor: torch.Tensor) -> bool:
    """True for the 56 2D backbone linear weights (attention QKV/out and MLP projections)."""
    return tensor.ndim == 2 and min(tensor.shape) >= 32 and any(tag in name for tag in BACKBONE_2D_TAGS)


def delta_l2(delta: dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(v.float().pow(2).sum()) for v in delta.values()))


@torch.no_grad()
def polar_orthogonalize(mat: torch.Tensor) -> torch.Tensor:
    """Nearest semi-orthogonal matrix via SVD polar factor `U @ Vh`."""
    U, _, Vh = torch.linalg.svd(mat, full_matrices=False)
    return U @ Vh


@torch.no_grad()
def svd_polar_matrix(
    mats: list[torch.Tensor],
    rank_fracs: list[float],
    weights: list[float],
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """K-way SVD rank-split + left/right polar whitening on one 2D weight delta."""
    if len(mats) != len(rank_fracs) or len(mats) != len(weights):
        raise ValueError("mats, rank_fracs, and weights must have identical length")
    rmax = min(mats[0].shape)
    Us, Ss, Vhs = [], [], []
    used = 0
    k_exp = len(mats)
    for idx, (m, frac, w) in enumerate(zip(mats, rank_fracs, weights)):
        t = m.to(device=device, dtype=torch.float32)
        if idx == k_exp - 1:
            r = max(1, rmax - used)
        else:
            r = max(1, min(rmax - used - (k_exp - 1 - idx), int(round(rmax * frac))))
        used += r
        U, S, Vh = torch.linalg.svd(t, full_matrices=False)
        Us.append(U[:, :r])
        Ss.append(S[:r] * float(w))
        Vhs.append(Vh[:r, :])

    U_cat = torch.cat(Us, dim=1)
    S_cat = torch.cat(Ss, dim=0)
    Vh_cat = torch.cat(Vhs, dim=0)

    U_orth = polar_orthogonalize(U_cat)
    Vh_orth = polar_orthogonalize(Vh_cat)
    return ((U_orth * S_cat.unsqueeze(0)) @ Vh_orth).cpu()


@torch.no_grad()
def svd_polar_merge(
    experts: list[dict[str, torch.Tensor]],
    *,
    rank_fracs: list[float] | None = None,
    weights: list[float] | None = None,
    radius: float = 0.95,
    lock_control: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict]:
    """Control-Manifold-Locked SVD Polar Merge over K expert task vectors (expert 0 = anchor).

    Returns `(merged_delta_bf16, stats)`.
    """
    k_exp = len(experts)
    if k_exp < 2:
        raise ValueError("svd_polar_merge requires at least 2 expert deltas")
    if rank_fracs is None:
        rank_fracs = [0.55, 0.35, 0.10] if k_exp == 3 else [1.0 / k_exp] * k_exp
    if weights is None:
        weights = [1.0, 0.55, 0.30] if k_exp == 3 else [1.0] * k_exp

    anchor = experts[0]
    all_keys = sorted(set().union(*(e.keys() for e in experts)))
    out: dict[str, torch.Tensor] = {}
    n_svd = 0
    n_locked = 0
    n_capped = 0

    for k in all_keys:
        if k.endswith("rotary_emb.inv_freq"):
            continue
        ref = anchor.get(k)
        if ref is None:
            ref = next(e[k] for e in experts if k in e)

        if lock_control and is_control_tensor(k):
            n_locked += 1
            a_t = anchor[k].float() if k in anchor else torch.zeros_like(ref, dtype=torch.float32)
            merged_k = radius * a_t
        elif is_backbone_2d(k, ref):
            n_svd += 1
            mats = [e[k] if k in e else torch.zeros_like(ref) for e in experts]
            merged_k = svd_polar_matrix(mats, rank_fracs, weights, device=device)
        else:
            merged_k = torch.zeros_like(ref, dtype=torch.float32)
            for e, w in zip(experts, weights):
                if k in e:
                    merged_k.add_(e[k].float(), alpha=float(w))

        # Per-tensor Frobenius radial cap relative to anchor expert: ||dW_k||_F <= radius * ||dAnchor_k||_F
        if radius > 0.0 and k in anchor:
            anchor_norm = float(anchor[k].float().norm())
            cur_norm = float(merged_k.norm())
            cap = radius * anchor_norm
            if anchor_norm > 1e-12 and cur_norm > cap:
                merged_k.mul_(cap / cur_norm)
                n_capped += 1

        out[k] = merged_k.to(dtype=torch.bfloat16)

    stats = {
        "method": "svd_polar",
        "num_experts": k_exp,
        "rank_fracs": rank_fracs,
        "weights": weights,
        "radius": radius,
        "lock_control": lock_control,
        "n_svd_matrices": n_svd,
        "n_locked_control": n_locked,
        "n_capped_tensors": n_capped,
        "l2_merged": round(delta_l2(out), 4),
        "l2_anchor": round(delta_l2(anchor), 4),
    }
    return out, stats


@torch.no_grad()
def weight_soup(
    base_sd: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
    scale: float = 0.75,
) -> dict[str, torch.Tensor]:
    """Return `base + scale * delta` (used for Stage 2 Dual-Mode SFT 0.75x soup)."""
    out = {}
    for k, v in base_sd.items():
        if k in delta and not k.endswith("rotary_emb.inv_freq"):
            out[k] = (v.float() + float(scale) * delta[k].float()).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Basil-1B Control-Manifold-Locked SVD Polar Merger & Weight Soup")
    ap.add_argument("--config", type=str, default=None, help="Optional JSON config file")
    ap.add_argument("--mode", choices=["svd_polar", "soup"], default="svd_polar")
    ap.add_argument("--base-ckpt", type=str, default=None, help="Base HF checkpoint dir/repo (required to save full ckpt)")
    ap.add_argument("--experts", nargs="+", default=None, help="Expert delta `.pt` files (expert 0 = anchor, e.g. Math)")
    ap.add_argument("--rank-fracs", nargs="+", type=float, default=None, help="SVD rank fractions (default: 0.55 0.35 0.10)")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="Expert weights (default: 1.0 0.55 0.30)")
    ap.add_argument("--radius", type=float, default=0.95, help="Per-tensor radial norm cap relative to anchor")
    ap.add_argument("--no-lock-control", dest="lock_control", action="store_false", default=True)
    ap.add_argument("--soup-scale", type=float, default=0.75)
    ap.add_argument("--out-delta", type=str, default=None, help="Output path for merged BF16 delta `.pt`")
    ap.add_argument("--out-ckpt", type=str, default=None, help="Output directory for full HF safetensors checkpoint")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.config:
        cfg = json.loads(Path(args.config).expanduser().read_text())
        for k, v in cfg.items():
            attr = k.replace("-", "_")
            if hasattr(args, attr):
                setattr(args, attr, v)
        args = ap.parse_args(argv, namespace=args)
    if not args.experts:
        ap.error("--experts is required")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    expert_deltas = [load_delta(p) for p in args.experts]

    if args.mode == "soup":
        if len(expert_deltas) != 1:
            raise ValueError("soup mode expects exactly 1 delta in --experts")
        merged_delta = {k: (v.float() * args.soup_scale).to(torch.bfloat16) for k, v in expert_deltas[0].items()}
        stats = {"method": "soup", "scale": args.soup_scale, "l2_merged": round(delta_l2(merged_delta), 4)}
    else:
        merged_delta, stats = svd_polar_merge(
            expert_deltas,
            rank_fracs=args.rank_fracs,
            weights=args.weights,
            radius=args.radius,
            lock_control=args.lock_control,
            device=args.device,
        )

    print(json.dumps(stats, indent=2), flush=True)

    if args.out_delta:
        p = Path(args.out_delta).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"delta": merged_delta, "meta": stats}, p)
        print(f"Saved merged delta to {p} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)

    if args.out_ckpt:
        if not args.base_ckpt:
            raise ValueError("--base-ckpt is required when saving --out-ckpt")
        model, _, ckpt_dir = load_basil_checkpoint(args.base_ckpt, device="cpu", dtype=torch.bfloat16)
        merged_sd = weight_soup(model.state_dict(), merged_delta, scale=1.0)
        out = save_basil_checkpoint(merged_sd, model.model_args, ckpt_dir, args.out_ckpt)
        print(f"Saved full HF checkpoint to {out}", flush=True)


if __name__ == "__main__":
    main()
