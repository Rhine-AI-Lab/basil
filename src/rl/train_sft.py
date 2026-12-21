"""Stage 2: Multi-GPU DDP Dual-Mode Canonical DUO-ELBO SFT Trainer for Basil-1B.

Trains on verified think (`<think>...</think>`) and direct (`<think></think>`) trajectories
using Basil's exact canonical block-aligned DUO-ELBO objective (`IGNORE_INDEX = -100` on tail
alignment padding, `diffusion_mask = True` across the full completion blocks).

Supports LoRA (`lora128`, `lora64`), backbone-only (`full_core`), and full fine-tuning (`full`),
plus optional `soup_scale` weight-soup export (e.g. `0.75` for the Basil-1B Stage 2 anchor).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .formatting import ChatTokenizer
from .lora import apply_lora, merged_state_dict
from .model import (
    IGNORE_INDEX,
    apply_delta,
    load_basil_checkpoint,
    load_delta,
    save_basil_checkpoint,
    save_delta,
)
from .train_rl import _all_reduce_avg, _init_dist, load_jsonl


def layout_think(
    tok: ChatTokenizer,
    problem: str,
    raw_text: str,
    bs: int,
    max_len: int,
) -> tuple[list[int], int, int, int] | None:
    """Build canonical Basil think-mode `(full_ids, p_len, target_len, clen)`."""
    if "</think>" not in raw_text:
        return None
    reasoning_part, answer_part = raw_text.rsplit("</think>", 1)
    reasoning_part = reasoning_part.strip()
    if reasoning_part.startswith("<think>"):
        reasoning_part = reasoning_part[len("<think>"):].strip()
    answer_part = answer_part.replace("<|im_end|>", "").strip()
    if not reasoning_part or not answer_part:
        return None

    p_ids = tok.generation_prompt(tok.prompt_ids(problem), think=True, align_block=bs)
    target = tok.target_ids(reasoning_part, answer_part)
    tail = -len(target) % bs
    if len(p_ids) + len(target) + tail > max_len:
        return None
    full = list(p_ids) + list(target) + [tok.pad_id] * tail
    return full, len(p_ids), len(target), len(target) + tail


def layout_direct(
    tok: ChatTokenizer,
    problem: str,
    answer_text: str,
    bs: int,
    max_len: int,
) -> tuple[list[int], int, int, int] | None:
    """Build canonical Basil no-think/direct-mode `(full_ids, p_len, target_len, clen)`."""
    ans = answer_text.replace("<|im_end|>", "").strip()
    if "</think>" in ans:
        ans = ans.rsplit("</think>", 1)[-1].strip()
    if not ans:
        return None
    p_ids = tok.generation_prompt(tok.prompt_ids(problem), think=False, align_block=bs)
    target = tok.encode_text(ans) + [tok.ids["im_end"]]
    tail = -len(target) % bs
    if len(p_ids) + len(target) + tail > max_len:
        return None
    full = list(p_ids) + list(target) + [tok.pad_id] * tail
    return full, len(p_ids), len(target), len(target) + tail


def duo_elbo_step(
    model,
    full_ids: list[int],
    p_len: int,
    target_len: int,
    clen: int,
    bs: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact canonical DUO-ELBO loss on one block-aligned SFT sequence."""
    seq_len = len(full_ids)
    tokens = torch.tensor([full_ids], dtype=torch.long, device=device)
    labels = torch.full((1, seq_len), IGNORE_INDEX, dtype=torch.long, device=device)
    labels[0, p_len : p_len + target_len] = tokens[0, p_len : p_len + target_len]
    doc_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    dmask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
    dmask[0, p_len : p_len + clen] = True
    n_blocks = seq_len // bs
    t_blocks = 0.005 + 0.99 * torch.rand((1, n_blocks), device=device)
    amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        out = model.forward_duo_elbo(tokens, labels=labels, doc_ids=doc_ids, diffusion_mask=dmask, t_blocks=t_blocks)
    return out["loss"].float()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Basil-1B Dual-Mode Canonical DUO-ELBO SFT Trainer")
    ap.add_argument("--config", type=str, default=None, help="Optional JSON config file")
    ap.add_argument("--ckpt", type=str, default="Rhine-AI/basil-1b")
    ap.add_argument("--init-delta", type=str, default=None)
    ap.add_argument("--init-delta-scale", type=float, default=1.0)
    ap.add_argument(
        "--data",
        type=str,
        required=False,
        help="JSONL with {'problem', 'text', 'think': true/false} rows",
    )
    ap.add_argument("--out-dir", type=str, default="outputs/sft_dual_mode")
    ap.add_argument("--scope", choices=["lora128", "lora64", "full_core", "full"], default="lora128")
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--grad-accum", type=int, default=12)
    ap.add_argument("--lr", type=float, default=7.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--soup-scale", type=float, default=0.75, help="Optional pre/post-SFT soup scale (0 disables)")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--save-full-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.config:
        cfg = json.loads(Path(args.config).expanduser().read_text())
        for k, v in cfg.items():
            attr = k.replace("-", "_")
            if hasattr(args, attr):
                setattr(args, attr, v)
        args = ap.parse_args(argv, namespace=args)
    if not args.data:
        ap.error("--data is required (either via CLI or --config)")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rank, world, device = _init_dist()
    out_dir = Path(args.out_dir).expanduser()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    rng = random.Random(args.seed + 1009 * rank)
    torch.manual_seed(args.seed + 1009 * rank)

    model, tok, ckpt_dir = load_basil_checkpoint(args.ckpt, device=device, dtype=torch.float32)
    if args.init_delta:
        apply_delta(model, load_delta(args.init_delta), scale=args.init_delta_scale)
    model.eval()  # Keep deterministic inference loop count & loopholing rate=1.0

    base_cpu = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()} if rank == 0 else None
    bs = model.model_args.block_size

    is_lora = args.scope in ("lora64", "lora128")
    if is_lora:
        rank_r = 128 if args.scope == "lora128" else 64
        trainable = apply_lora(model, rank=rank_r, alpha=args.lora_alpha)
    elif args.scope == "full_core":
        for p in model.parameters():
            p.requires_grad_(False)
        trainable = []
        for name, p in model.named_parameters():
            if any(tag in name for tag in (".attn_qkv.weight", ".attn_out.weight", ".mlp.0.weight", ".mlp.2.weight")):
                p.requires_grad_(True)
                trainable.append(p)
    else:
        trainable = [p for n, p in model.named_parameters() if not n.endswith("rotary_emb.inv_freq")]
        for p in trainable:
            p.requires_grad_(True)

    if world > 1:
        for p in trainable:
            dist.broadcast(p.data, src=0)

    # Load and lay out dual-mode dataset
    raw_rows = load_jsonl(args.data)
    examples: list[tuple[list[int], int, int, int]] = []
    for r in raw_rows[rank::world]:
        prob = r.get("problem", "")
        text = r.get("text", "")
        if not prob or not text:
            continue
        is_think = bool(r.get("think", "</think>" in text))
        laid = layout_think(tok, prob, text, bs, args.max_len) if is_think else layout_direct(tok, prob, text, bs, args.max_len)
        if laid is not None:
            examples.append(laid)
    if not examples:
        raise RuntimeError(f"Rank {rank} found zero valid formatted SFT rows in {args.data}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    ema_sd = {k: v.detach().cpu().float().clone() for k, v in (merged_state_dict(model) if is_lora else model.state_dict()).items()} if rank == 0 else None

    t0 = time.time()
    log_rows: list[dict] = []
    for step in range(1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_now = args.lr * (step / max(args.warmup_steps, 1))
        else:
            prog = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            full_ids, p_len, t_len, clen = examples[rng.randrange(len(examples))]
            loss = duo_elbo_step(model, full_ids, p_len, t_len, clen, bs, device) / float(args.grad_accum)
            loss.backward()
            loss_acc += float(loss.item())

        for p in trainable:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            _all_reduce_avg(p.grad, world)
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()

        if rank == 0 and ema_sd is not None:
            cur_sd = merged_state_dict(model) if is_lora else model.state_dict()
            d_ema = args.ema_decay
            with torch.no_grad():
                for k, v in cur_sd.items():
                    if k in ema_sd:
                        ema_sd[k].mul_(d_ema).add_(v.detach().float().cpu(), alpha=1.0 - d_ema)

        mean_loss = float(_all_reduce_avg(torch.tensor(loss_acc, device=device), world).item())
        if rank == 0 and (step == 1 or step % 20 == 0 or step == args.steps):
            row = {
                "step": step,
                "loss": round(mean_loss, 5),
                "grad_norm": round(gn, 3),
                "lr": lr_now,
                "elapsed_s": round(time.time() - t0, 1),
            }
            log_rows.append(row)
            print(
                f"[SFT step {step:4d}/{args.steps}] elbo={row['loss']:.4f} gn={row['grad_norm']:.2f} "
                f"lr={lr_now:.2e} ({row['elapsed_s']:.0f}s)",
                flush=True,
            )

        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            meta = {"step": step, "scope": args.scope, "lr": args.lr, "ckpt": str(args.ckpt)}
            l2 = save_delta(ema_sd, base_cpu, out_dir / f"delta_ema_step-{step}.pt", meta=meta)
            (out_dir / "train_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")
            print(f"[SFT] Saved step-{step} EMA delta (L2={l2:.4f})", flush=True)
            if step == args.steps and args.save_full_ckpt:
                if args.soup_scale > 0.0:
                    soup_sd = {
                        k: (base_cpu[k] + args.soup_scale * (ema_sd[k] - base_cpu[k]))
                        if not k.endswith("rotary_emb.inv_freq")
                        else base_cpu[k]
                        for k in base_cpu
                    }
                    save_basil_checkpoint(soup_sd, model.model_args, ckpt_dir, out_dir / f"ckpt_soup_{args.soup_scale:g}")
                else:
                    save_basil_checkpoint(ema_sd, model.model_args, ckpt_dir, out_dir / f"ckpt_ema_step-{step}")

        if world > 1:
            dist.barrier()

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
