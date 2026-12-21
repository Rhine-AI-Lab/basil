"""Stage 5: Multi-GPU DDP Block-Wise Temporal Self-Distillation (TSD) Trainer for Basil-1B-TSD.

Distills Basil-1B's own late-step (commit-time) token predictions back into earlier denoising
steps within every 32-token block so multi-token samplers (`prefix_eb`, `gated_of`, `self_of`)
achieve higher accuracy and faster parallel convergence:
  1. Reward-Gated Traced Rollouts: Decodes verified-correct rollouts with exact stepwise block
     diffusion, recording per-block trajectory states `x_t^{(b, s)}`, exact commit step `c_i`,
     and commit-time top-K (`K = 8`) teacher probabilities `p_com`.
  2. Vectorized Block-Wise TSD Update: Evaluates ALL blocks in one parallel FlexAttention pass
     across 3 stratified earlier trajectory bands `[(0.0, 0.33), (0.33, 0.67), (0.67, 1.0)]`
     and minimizes top-K Jensen-Shannon Divergence (`jsd_beta = 0.5`) on undecided slots `c_i > t_b`.
  3. Paired-Seed Reverse-KL Anchor: Anchors against frozen `Basil-1B` with identical RNG seed so
     Huginn's `loop_state_init="noise"` cancels 100% (`ref_kl == 0.0` at step 0).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .engine import build_traced_engine
from .fast_engine import fresh_noise
from .model import (
    BasilInference,
    apply_delta,
    load_basil_checkpoint,
    load_delta,
    save_basil_checkpoint,
    save_delta,
)
from .rewards import reward_batch
from .train_rl import _all_reduce_avg, _init_dist, load_jsonl


@torch.no_grad()
def rollout_one_traced(
    engine,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    top_k: int = 8,
) -> dict:
    """Exact stepwise block-diffusion rollout recording trajectory states and commit-time top-K teacher probs."""
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget < B_sz:
        return {}

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)

    generated: list[int] = []
    block_traces: dict[int, dict] = {}
    ent_early_sum = 0.0
    ent_early_cnt = 0
    hit_eos = False

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            engine.extend_cache(x0, lo)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise(inf, (1, B_sz)), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        latent_cur = None

        traj_xt = torch.empty((n_valid, B_sz), dtype=torch.int32, device="cpu")
        commit_step = torch.full((B_sz,), -1, dtype=torch.int16, device="cpu")
        tk_vals = torch.zeros((B_sz, top_k), dtype=torch.float16, device="cpu")
        tk_idx = torch.zeros((B_sz, top_k), dtype=torch.int32, device="cpu")

        for step in range(n_valid):
            traj_xt[step].copy_(xt[0].to(torch.int32), non_blocking=False)
            open_pos = valid & ~frozen
            drawn, scores, ent, lat_out, hid_out = engine.forward_block_with_hidden(
                xt, b, alphas[step : step + 1].reshape(1, 1), latent_cur
            )
            latent_cur = lat_out
            if step < max(1, n_valid // 3):
                ent_early_sum += float(ent[0][open_pos].mean().item())
                ent_early_cnt += 1

            pick = int(scores[0].masked_fill(~open_pos, float("-inf")).argmax().item())
            logits_1 = inf.logits(hid_out[:, pick : pick + 1]).float()
            probs_1 = F.softmax(logits_1, dim=-1)[0, 0]
            vals, idxs = probs_1.topk(top_k, dim=-1)

            commit_step[pick] = step
            tk_vals[pick].copy_(vals.to(torch.float16), non_blocking=False)
            tk_idx[pick].copy_(idxs.to(torch.int32), non_blocking=False)

            xt[0, pick] = drawn[0, pick]
            frozen[pick] = True

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        block_traces[b] = {
            "n_valid": n_valid,
            "traj_xt": traj_xt,
            "commit_step": commit_step,
            "tk_vals": tk_vals,
            "tk_idx": tk_idx,
        }

        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            hit_eos = True
            break
        generated.extend(toks)

    c_len = len(generated)
    c_end = p_len + c_len if hit_eos else (p_len + c_len - 1)
    used_len = min(engine.max_seq, (max(block_traces.keys()) + 1) * B_sz) if block_traces else p_len
    return {
        "full_ids": x0[0, :used_len].tolist(),
        "p_len": p_len,
        "c_len": c_len,
        "c_end": c_end,
        "hit_eos": hit_eos,
        "generated_ids": generated,
        "block_traces": block_traces,
        "early_entropy": ent_early_sum / max(ent_early_cnt, 1),
    }


def build_tsd_batch_tensors(
    tr: dict,
    alphas_cpu: torch.Tensor,
    band: tuple[float, float],
    rng: random.Random,
    bs: int,
    top_k: int,
    device: torch.device,
):
    """Assemble one full-sequence `[x0; xt]` TSD training instance by sampling `t_b` in `band` per block."""
    full_ids = tr["full_ids"]
    seq_len = len(full_ids)
    nb = seq_len // bs
    p_len = tr["p_len"]
    c_end = tr["c_end"]

    x0 = torch.tensor([full_ids], dtype=torch.long)
    xt = x0.clone()
    alpha_blocks = torch.ones((1, nb), dtype=torch.float32)
    valid_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    tk_vals_full = torch.zeros((seq_len, top_k), dtype=torch.float32)
    tk_idx_full = torch.zeros((seq_len, top_k), dtype=torch.long)

    gap_sum = 0.0
    gap_cnt = 0
    for b, bt in tr["block_traces"].items():
        lo, hi = b * bs, (b + 1) * bs
        if hi > seq_len or bt["n_valid"] < 2:
            continue
        nv = bt["n_valid"]
        t_lo = int(math.floor(band[0] * (nv - 1)))
        t_hi = max(t_lo, min(nv - 2, int(math.floor(band[1] * (nv - 1)))))
        t_b = rng.randint(t_lo, t_hi)

        xt[0, lo:hi] = bt["traj_xt"][t_b].to(torch.long)
        alpha_blocks[0, b] = float(alphas_cpu[t_b].item())

        cstep = bt["commit_step"]
        pos_abs = torch.arange(lo, hi)
        v_blk = (cstep > t_b) & (cstep >= 0) & (pos_abs >= p_len) & (pos_abs <= c_end)
        if v_blk.any():
            valid_mask[0, lo:hi] = v_blk
            tk_vals_full[lo:hi] = bt["tk_vals"].float()
            tk_idx_full[lo:hi] = bt["tk_idx"].long()
            gaps = (cstep[v_blk].float() - float(t_b)) / float(max(nv, 1))
            gap_sum += float(gaps.sum().item())
            gap_cnt += int(v_blk.sum().item())

    sel_idx = valid_mask[0].nonzero(as_tuple=False).squeeze(-1)
    return (
        x0.to(device),
        xt.to(device),
        alpha_blocks.to(device),
        valid_mask.to(device),
        tk_vals_full[sel_idx].to(device),
        tk_idx_full[sel_idx].to(device),
        gap_sum / max(gap_cnt, 1),
    )


def topk_jsd_loss(
    student_log_probs: torch.Tensor,
    teacher_probs_k: torch.Tensor,
    teacher_idx_k: torch.Tensor,
    jsd_beta: float = 0.5,
) -> torch.Tensor:
    """Top-K Jensen-Shannon Divergence `JSD_beta(p_teacher || p_student)` on selected undecided positions."""
    slp_k = torch.gather(student_log_probs, -1, teacher_idx_k)
    sp_k = slp_k.exp()
    tp_k = teacher_probs_k
    tlp_k = torch.log(tp_k.clamp_min(1e-10))
    m_k = jsd_beta * tp_k + (1.0 - jsd_beta) * sp_k
    lm_k = torch.log(m_k.clamp_min(1e-10))
    jsd_tok = jsd_beta * (tp_k * (tlp_k - lm_k)).sum(dim=-1) + (1.0 - jsd_beta) * (sp_k * (slp_k - lm_k)).sum(dim=-1)
    return jsd_tok.mean()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Basil-1B Block-Wise Temporal Self-Distillation (TSD) Trainer")
    ap.add_argument("--config", type=str, default=None, help="Optional JSON config file")
    ap.add_argument("--ckpt", type=str, default="Rhine-AI/basil-1b")
    ap.add_argument("--init-delta", type=str, default=None)
    ap.add_argument("--init-delta-scale", type=float, default=1.0)
    ap.add_argument("--data", type=str, required=False, help="JSONL with {'problem', 'answer'} rows")
    ap.add_argument("--out-dir", type=str, default="outputs/tsd_run")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--steps-per-round", type=int, default=50)
    ap.add_argument("--rollouts-per-round", type=int, default=64)
    ap.add_argument("--think-frac", type=float, default=0.75)
    ap.add_argument("--max-new-tokens-think", type=int, default=1024)
    ap.add_argument("--max-new-tokens-nothink", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--jsd-beta", type=float, default=0.5)
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--ema-decay", type=float, default=0.95)
    ap.add_argument("--grade-workers", type=int, default=4)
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

    student, tok, ckpt_dir = load_basil_checkpoint(args.ckpt, device=device, dtype=torch.float32)
    if args.init_delta:
        apply_delta(student, load_delta(args.init_delta), scale=args.init_delta_scale)
    student.eval()  # Deterministic loop count & loophole_rate=1.0 matching ref_model

    ref_cpu = {k: v.detach().cpu().float().clone() for k, v in student.state_dict().items()} if rank == 0 else None
    ref_model = copy.deepcopy(student).to(device=device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ema_sd = {k: v.detach().cpu().float().clone() for k, v in student.state_dict().items()} if rank == 0 else None
    trainable = [p for n, p in student.named_parameters() if not n.endswith("rotary_emb.inv_freq")]
    for p in trainable:
        p.requires_grad_(True)
    if world > 1:
        for p in trainable:
            dist.broadcast(p.data, src=0)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    pool = load_jsonl(args.data)
    rng_pool = random.Random(args.seed + 97 * rank)
    rng_pool.shuffle(pool)

    bs = student.model_args.block_size
    alphas_cpu = student.noise.alpha_t(torch.linspace(1.0, 0.0, bs + 1)).cpu()
    t_bands = [(0.0, 0.33), (0.33, 0.67), (0.67, 1.0)]
    total_steps = args.rounds * args.steps_per_round
    global_step = 0
    t_start = time.time()
    log_rows: list[dict] = []

    for r_idx in range(args.rounds):
        # 1. Collect fresh verified on-policy traced rollouts
        gen_model = copy.deepcopy(student).to(device=device, dtype=torch.bfloat16)
        if hasattr(gen_model.backbone, "rotary_emb"):
            gen_model.backbone.rotary_emb.inv_freq.data = gen_model.backbone.rotary_emb.inv_freq.data.float()
        gen_model.eval()
        inf = BasilInference(gen_model, tok, device=device)
        engine = build_traced_engine(inf, max_seq=args.max_seq_len, use_compile=True)

        start = (r_idx * args.rollouts_per_round) % max(len(pool) - args.rollouts_per_round, 1)
        batch_items = pool[start : start + args.rollouts_per_round]
        n_th = int(round(len(batch_items) * args.think_frac))
        splits = [
            (batch_items[:n_th], True, args.max_new_tokens_think),
            (batch_items[n_th:], False, args.max_new_tokens_nothink),
        ]

        torch.manual_seed(args.seed + 1000 * r_idx + 31 * rank)
        torch.cuda.manual_seed_all(args.seed + 1000 * r_idx + 31 * rank)

        verified: list[dict] = []
        n_total = 0
        for sub_items, think, max_tok in splits:
            traces, texts, golds = [], [], []
            for it in sub_items:
                p_ids = inf.build_prompt(it["problem"], max_tok, think=think)
                if len(p_ids) + 64 >= args.max_seq_len:
                    continue
                tr = rollout_one_traced(engine, p_ids, max_new_tokens=max_tok, top_k=args.top_k)
                if not tr or not tr.get("block_traces") or tr["c_len"] < 16:
                    continue
                traces.append(tr)
                texts.append(tok.decode(tr["generated_ids"], skip_special_tokens=False))
                golds.append(str(it["answer"]))
            if not traces:
                continue
            grades = reward_batch(texts, golds, think=think, workers=args.grade_workers)
            for tr, gr in zip(traces, grades):
                n_total += 1
                if gr["reward"] > 0.5 and gr["closed"] > 0.5:
                    full = tr["full_ids"][: args.max_seq_len]
                    pad_len = min(args.max_seq_len, ((len(full) + 127) // 128) * 128)
                    full = full[:pad_len] + [tok.pad_id] * max(0, pad_len - len(full))
                    tr["full_ids"] = full
                    tr["c_end"] = min(tr["c_end"], pad_len - 1)
                    tr.pop("generated_ids", None)
                    verified.append(tr)

        del engine, inf, gen_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if rank == 0:
            print(f"[TSD Round {r_idx + 1}/{args.rounds}] rank0 verified={len(verified)}/{n_total}", flush=True)

        # 2. Vectorized TSD updates
        rng = random.Random(args.seed + 101 * r_idx + rank)
        for local_step in range(args.steps_per_round):
            global_step += 1
            if global_step <= 10:
                lr_now = args.lr * (global_step / 10.0)
            else:
                prog = (global_step - 10) / max(total_steps - 10, 1)
                lr_now = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            opt.zero_grad(set_to_none=True)
            acc_jsd = acc_kl = acc_gap = 0.0
            denom = float(args.grad_accum * len(t_bands))

            if verified:
                for ga in range(args.grad_accum):
                    tr = verified[rng.randrange(len(verified))]
                    for bi, band in enumerate(t_bands):
                        x0, xt, ab, vmask, tkv, tki, gap = build_tsd_batch_tensors(
                            tr, alphas_cpu, band, rng, bs, args.top_k, device
                        )
                        if int(vmask.sum().item()) == 0:
                            continue
                        fwd_seed = args.seed * 10000 + global_step * 1000 + rank * 100 + ga * 10 + bi
                        with torch.no_grad():
                            torch.manual_seed(fwd_seed)
                            lg_ref = ref_model.forward_noisy_logits(x0, xt, ab, vmask)
                            lsm_ref = F.log_softmax(lg_ref, dim=-1)

                        torch.manual_seed(fwd_seed)
                        lg_s = student.forward_noisy_logits(x0, xt, ab, vmask)
                        lsm_s = F.log_softmax(lg_s, dim=-1)
                        p_s = lsm_s.exp()

                        tsd_loss = topk_jsd_loss(lsm_s, tkv, tki, jsd_beta=args.jsd_beta)
                        kl_ref = (p_s * (lsm_s - lsm_ref)).sum(dim=-1).mean()
                        loss = (tsd_loss + args.beta_kl * kl_ref) / denom
                        loss.backward()

                        acc_jsd += float(tsd_loss.item()) / denom
                        acc_kl += float(kl_ref.item()) / denom
                        acc_gap += gap / denom

            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                _all_reduce_avg(p.grad, world)
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            opt.step()

            if rank == 0 and ema_sd is not None:
                cur_sd = student.state_dict()
                d_ema = args.ema_decay
                with torch.no_grad():
                    for k, v in cur_sd.items():
                        ema_sd[k].mul_(d_ema).add_(v.detach().float().cpu(), alpha=1.0 - d_ema)

            if global_step == 1 or global_step % 10 == 0 or local_step == args.steps_per_round - 1:
                st_t = _all_reduce_avg(torch.tensor([acc_jsd, acc_kl, acc_gap], device=device), world)
                if rank == 0:
                    row = {
                        "step": global_step,
                        "round": r_idx + 1,
                        "tsd_jsd": round(float(st_t[0]), 5),
                        "ref_kl": round(float(st_t[1]), 5),
                        "mean_gap": round(float(st_t[2]), 3),
                        "grad_norm": round(gn, 3),
                        "lr": lr_now,
                        "elapsed_s": round(time.time() - t_start, 1),
                    }
                    log_rows.append(row)
                    print(
                        f"[TSD step {global_step:3d}/{total_steps}] jsd={row['tsd_jsd']:.5f} "
                        f"ref_kl={row['ref_kl']:.5f} gap={row['mean_gap']:.3f} gn={row['grad_norm']:.2f}",
                        flush=True,
                    )

        if world > 1:
            dist.barrier()
        if rank == 0:
            meta = {"round": r_idx + 1, "step": global_step, "lr": args.lr, "beta_kl": args.beta_kl, "jsd_beta": args.jsd_beta}
            l2 = save_delta(ema_sd, ref_cpu, out_dir / f"tsd_ema_r{r_idx + 1}_step{global_step}.pt", meta=meta)
            (out_dir / "train_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")
            print(f"[TSD] Saved Round {r_idx + 1} EMA delta (L2={l2:.4f})", flush=True)
            if r_idx == args.rounds - 1 and args.save_full_ckpt:
                save_basil_checkpoint(ema_sd, student.model_args, ckpt_dir, out_dir / f"ckpt_tsd_step-{global_step}")
        if world > 1:
            dist.barrier()

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
