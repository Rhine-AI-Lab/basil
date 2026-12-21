"""Multi-GPU DDP Clipped GDSD RLVR Trainer for Basil-1B (Stages 1 & 3: Math / Code / STEM).

Implements the exact Basil-1B post-training RL algorithm:
  - On-policy block-diffusion rollouts with dynamic oversampling (dropping zero-variance prompt groups)
  - Unified verifiable grading (Math `math_verify`, sandboxed Python Code IO/Unit Tests, STEM MCQ)
  - Leave-one-out (LOO) group advantages
  - `fp32` DUO-ELBO scoring with `M=2` Monte-Carlo noise draws and `mu=4` inner PPO/GDSD epochs
  - Length-normalized PPO trust-region clipping (`clip_len_ref=200`, `eps=0.2`)
  - Per-token squared KL anchor (`beta=0.167`) to frozen reference policy
  - RL EMA weights (`ema_decay=0.92`) exported as compact BF16 deltas and/or full HF checkpoints
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .gdsd import advantages, gdsd_loss
from .model import save_basil_checkpoint, save_delta
from .policy import BasilPolicy
from .rewards import reward_batch


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).expanduser().open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _init_dist() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend=os.environ.get("BASIL_DIST_BACKEND", "nccl"))
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        return rank, world, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, dev


def _all_reduce_avg(tensor: torch.Tensor, world: int) -> torch.Tensor:
    if world > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return tensor


def _all_reduce_sum(tensor: torch.Tensor, world: int) -> torch.Tensor:
    if world > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Basil-1B Clipped GDSD RLVR Trainer")
    ap.add_argument("--config", type=str, default=None, help="Optional JSON config file (CLI flags override)")
    ap.add_argument("--ckpt", type=str, default="Rhine-AI/basil-1b", help="Local checkpoint dir or HF Hub repo ID")
    ap.add_argument("--init-delta", type=str, default=None, help="Optional BF16 delta `.pt` applied to init weights")
    ap.add_argument("--init-delta-scale", type=float, default=1.0)
    ap.add_argument("--data", type=str, required=False, help="JSONL dataset with {'problem', 'answer'} rows")
    ap.add_argument("--out-dir", type=str, default="outputs/rl_run")
    ap.add_argument("--steps", type=int, default=54)
    ap.add_argument("--prompts-per-step", type=int, default=32, help="Kept active prompts per step (total across ranks)")
    ap.add_argument("--group-size", type=int, default=8, help="Rollouts per prompt (G)")
    ap.add_argument("--oversample-factor", type=float, default=2.5, help="Dynamic oversampling multiplier")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--think", action="store_true", default=True)
    ap.add_argument("--no-think", dest="think", action="store_false")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--mu", type=int, default=4, help="Inner GDSD epochs per rollout batch")
    ap.add_argument("--mc", type=int, default=2, help="Monte-Carlo noise draws M per sequence")
    ap.add_argument("--microbatch", type=int, default=4, help="Scoring microbatch size per rank")
    ap.add_argument("--psi", type=float, default=1.0)
    ap.add_argument("--eps-low", type=float, default=0.2)
    ap.add_argument("--eps-high", type=float, default=0.2)
    ap.add_argument("--clip-len-ref", type=float, default=200.0)
    ap.add_argument("--beta", type=float, default=0.167, help="Per-token KL anchor weight")
    ap.add_argument("--kl-mode", type=str, default="per_token", choices=["per_token", "per_token_mean", "batch"])
    ap.add_argument("--t-min", type=float, default=0.001)
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--score-precision", type=str, default="fp32", choices=["fp32", "head32", "bf16"])
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--ema-decay", type=float, default=0.92)
    ap.add_argument("--rollout-slots", type=int, default=32)
    ap.add_argument("--grade-workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--save-full-ckpt", action="store_true", help="Also write full HF safetensors at final step")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.config:
        cfg = json.loads(Path(args.config).expanduser().read_text())
        for k, v in cfg.items():
            attr = k.replace("-", "_")
            if hasattr(args, attr):
                setattr(args, attr, v)
        # Re-parse CLI so explicit flags take precedence over config file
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

    pool = load_jsonl(args.data)
    rng = random.Random(args.seed + 1009 * rank)
    rng.shuffle(pool)

    max_seq = max(2048, ((args.max_new_tokens + 768) // 128 + 1) * 128)
    policy = BasilPolicy(
        args.ckpt,
        device=device,
        init_delta=args.init_delta,
        init_delta_scale=args.init_delta_scale,
        rollout_slots=args.rollout_slots,
        max_seq=max_seq,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        score_precision=args.score_precision,
    )

    ref_model = None
    if args.beta > 0.0:
        ref_model = copy.deepcopy(policy.train).to(device=device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    base_cpu = {k: v.detach().cpu().float().clone() for k, v in policy.state_dict().items()} if rank == 0 else None
    ema_sd = {k: v.detach().cpu().float().clone() for k, v in policy.state_dict().items()} if rank == 0 else None

    trainable = policy.trainable_parameters()
    if world > 1:
        for p in trainable:
            dist.broadcast(p.data, src=0)
        policy.sync()

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    cursor = 0
    log_rows: list[dict] = []
    t_start = time.time()

    prompts_per_rank = max(1, math.ceil(args.prompts_per_step / world))
    oversample_per_rank = max(prompts_per_rank, int(round(prompts_per_rank * args.oversample_factor)))

    for step in range(1, args.steps + 1):
        t_step = time.time()
        lr_now = args.lr * min(1.0, step / max(args.warmup_steps, 1))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # 1. Sample candidate prompts and generate G rollouts per prompt
        cand_items = []
        for _ in range(oversample_per_rank):
            cand_items.append(pool[cursor % len(pool)])
            cursor += 1
            if cursor % len(pool) == 0:
                rng.shuffle(pool)

        cand_prompts = [policy.prompt(it["problem"], args.max_new_tokens, think=args.think) for it in cand_items]
        expanded_prompts = [p for p in cand_prompts for _ in range(args.group_size)]
        expanded_golds = [str(it["answer"]) for it in cand_items for _ in range(args.group_size)]

        completions = policy.rollout(
            expanded_prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed + step * 1000 + rank * 17,
        )
        texts = [policy.decode(c) for c in completions]
        grades = reward_batch(texts, expanded_golds, think=args.think, workers=args.grade_workers)

        # 2. Dynamic oversampling filter: keep groups with non-zero variance (0 < sum(r) < G)
        kept_rows: list[tuple[list[int], list[bool]]] = []
        kept_rewards: list[float] = []
        kept_groups = 0
        all_rewards = [g["reward"] for g in grades]
        all_closed = [g["closed"] for g in grades]

        for gi in range(len(cand_items)):
            lo, hi = gi * args.group_size, (gi + 1) * args.group_size
            grp_r = all_rewards[lo:hi]
            if 0.0 < sum(grp_r) < args.group_size:
                for idx in range(lo, hi):
                    hit_stop = len(completions[idx]) < args.max_new_tokens
                    kept_rows.append(policy.layout(expanded_prompts[idx], completions[idx], hit_stop))
                    kept_rewards.append(all_rewards[idx])
                kept_groups += 1
                if kept_groups >= prompts_per_rank:
                    break

        # Fallback if a rank had zero non-trivial groups: take first group with zero advantage so DDP stays synced
        if not kept_rows:
            for idx in range(args.group_size):
                hit_stop = len(completions[idx]) < args.max_new_tokens
                kept_rows.append(policy.layout(expanded_prompts[idx], completions[idx], hit_stop))
                kept_rewards.append(all_rewards[idx])

        tokens, noised = policy.collate(kept_rows)
        n_rows_local = tokens.shape[0]
        n_tok = noised.sum(dim=1).float()
        adv = advantages(torch.tensor(kept_rewards, device=device), args.group_size, kind="loo")

        global_rows = float(_all_reduce_sum(torch.tensor(float(n_rows_local), device=device), world).item())
        global_tok_mean = float(
            _all_reduce_sum(n_tok.sum(), world).item() / max(global_rows, 1.0)
        )

        # 3. Precompute MC noise schedules, S_old, and S_ref under paired seeds
        n_blocks = tokens.shape[1] // policy.bs
        mc_t = [policy.sample_t(n_rows_local, n_blocks, args.t_min, args.t_max, args.seed + step * 97 + m) for m in range(args.mc)]
        mc_seeds = [args.seed + step * 1009 + rank * 37 + m for m in range(args.mc)]

        s_old_list = []
        s_ref_list = []
        with torch.no_grad():
            for m in range(args.mc):
                so_chunks, sr_chunks = [], []
                for start in range(0, n_rows_local, args.microbatch):
                    end = min(start + args.microbatch, n_rows_local)
                    so_chunks.append(policy.score(tokens[start:end], noised[start:end], mc_t[m][start:end], mc_seeds[m] + start, grad=False))
                    if ref_model is not None:
                        sr_chunks.append(policy.score(tokens[start:end], noised[start:end], mc_t[m][start:end], mc_seeds[m] + start, grad=False, model=ref_model))
                s_old_list.append(torch.cat(so_chunks, dim=0))
                if ref_model is not None:
                    s_ref_list.append(torch.cat(sr_chunks, dim=0))
        s_old = torch.stack(s_old_list, dim=1)
        s_ref = torch.stack(s_ref_list, dim=1) if s_ref_list else None

        # 4. Inner Clipped GDSD epochs (mu = 4)
        last_stats: dict[str, float] = {}
        gn = 0.0
        for inner in range(args.mu):
            opt.zero_grad(set_to_none=True)
            for start in range(0, n_rows_local, args.microbatch):
                end = min(start + args.microbatch, n_rows_local)
                s_th_mc = [
                    policy.score(tokens[start:end], noised[start:end], mc_t[m][start:end], mc_seeds[m] + start, grad=True)
                    for m in range(args.mc)
                ]
                s_th = torch.stack(s_th_mc, dim=1)
                so_mb = s_th.detach() if inner == 0 else s_old[start:end]
                sr_mb = None if s_ref is None else s_ref[start:end]
                loss, st = gdsd_loss(
                    s_th,
                    so_mb,
                    adv[start:end],
                    psi=args.psi,
                    n_scored=global_tok_mean,
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    s_ref=sr_mb,
                    beta=args.beta,
                    kl_mode=args.kl_mode,
                    n_tok=n_tok[start:end],
                    clip_len_ref=args.clip_len_ref,
                    n_rows=global_rows,
                )
                loss.backward()
                last_stats = st

            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                _all_reduce_sum(p.grad, world)
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            opt.step()

        # Sync rollout copy + update RL EMA
        policy.sync()
        if rank == 0 and ema_sd is not None:
            cur = policy.state_dict()
            d_ema = args.ema_decay
            with torch.no_grad():
                for k, v in cur.items():
                    if k in ema_sd:
                        ema_sd[k].mul_(d_ema).add_(v.detach().float().cpu(), alpha=1.0 - d_ema)

        # Logging
        mean_r = float(_all_reduce_avg(torch.tensor(sum(all_rewards) / max(len(all_rewards), 1), device=device), world).item())
        mean_cl = float(_all_reduce_avg(torch.tensor(sum(all_closed) / max(len(all_closed), 1), device=device), world).item())
        if rank == 0:
            row = {
                "step": step,
                "reward": round(mean_r, 4),
                "closed": round(mean_cl, 4),
                "kept_groups_r0": kept_groups,
                "clipfrac": round(last_stats.get("clipfrac", 0.0), 4),
                "kl": round(last_stats.get("kl", 0.0), 5),
                "drift_per_tok": round(last_stats.get("drift_per_tok", 0.0), 5),
                "grad_norm": round(gn, 3),
                "lr": lr_now,
                "step_s": round(time.time() - t_step, 1),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            log_rows.append(row)
            print(
                f"[RL step {step:3d}/{args.steps}] r={row['reward']:.3f} cl={row['closed']:.3f} "
                f"clip={row['clipfrac']:.3f} kl={row['kl']:.4f} gn={row['grad_norm']:.2f} ({row['step_s']:.1f}s)",
                flush=True,
            )

        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            meta = {"step": step, "ckpt": str(args.ckpt), "lr": args.lr, "beta": args.beta}
            l2_ema = save_delta(ema_sd, base_cpu, out_dir / f"delta_ema_step-{step}.pt", meta=meta)
            l2_raw = save_delta(policy.state_dict(), base_cpu, out_dir / f"delta_raw_step-{step}.pt", meta=meta)
            (out_dir / "train_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")
            print(f"[RL] Saved step-{step} deltas: L2_ema={l2_ema:.4f}, L2_raw={l2_raw:.4f}", flush=True)
            if step == args.steps and args.save_full_ckpt:
                save_basil_checkpoint(ema_sd, policy.args, policy.ckpt_dir, out_dir / f"ckpt_ema_step-{step}")

        if world > 1:
            dist.barrier()

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
