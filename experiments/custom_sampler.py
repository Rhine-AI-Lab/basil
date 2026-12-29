#!/usr/bin/env python3
"""Custom Block-Diffusion Sampler Template for Basil-1B.

Demonstrates how to write and benchmark a new decoding rule directly on top of
`SigmaFastBlockEngine` without modifying kernel code:
  - Uses `forward_block(...)` + `extend_cache(...)` + `fresh_noise(...)`
  - Implements a simple confidence-threshold parallel commit rule:
    commit all open positions whose top-1 probability >= `--threshold`, always committing
    at least the single highest-confidence open position per pass.
  - Compares output, tok/s, and tokens-per-forward (TPF) against built-in `stepwise` and `gated_of`.

Usage:
  CUDA_VISIBLE_DEVICES=0 uv run python experiments/custom_sampler.py \
      --ckpt Rhine-AI/basil-1b --precision bf16 --threshold 0.90
"""
from __future__ import annotations

import argparse
import time

import torch

from basil_infer import SigmaFastBlockEngine, generate, load_basil_checkpoint
from basil_infer.fast_engine import derive_block_seed, fresh_noise
from basil_infer.samplers import HybridStats


@torch.no_grad()
def generate_confidence_threshold(
    engine: SigmaFastBlockEngine,
    prompt_ids: list[int],
    *,
    threshold: float = 0.90,
    max_new_tokens: int = 512,
    seed: int | None = 42,
) -> tuple[list[int], HybridStats]:
    """Commit all open positions with confidence >= `threshold` (min 1 per pass)."""
    t0 = time.time()
    stats = HybridStats()
    inf = engine.inf
    dev = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], stats

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=dev)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=dev)

    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=dev)
    alphas = inf.noise.alpha_t(ts)
    generated: list[int] = []

    for b in range(p_len // B_sz, (end_pos - 1) // B_sz + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            stats.forward_passes += engine.extend_cache(x0, lo, seed=seed, prompt_ids=prompt_ids)

        cols = torch.arange(lo, hi, device=dev)
        valid = (cols >= p_len) & (cols < end_pos)
        n_open = int(valid.sum().item())
        if n_open == 0:
            continue

        xt = torch.where(
            valid.unsqueeze(0),
            fresh_noise(inf, (1, B_sz), seed=seed, prompt_ids=prompt_ids, block_idx=b),
            x0[:, lo:hi],
        )
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=dev)
        step = 0
        latent_cur = None

        while n_open > 0:
            open_pos = valid & ~frozen
            ns = derive_block_seed(seed, prompt_ids, (b << 12) | step) if seed is not None else None
            drawn, scores, _, lat_out = engine.forward_block(
                xt, b, alphas[min(step, B_sz - 1) : min(step, B_sz - 1) + 1].reshape(1, 1),
                latent_cur, noise_seed=ns,
            )
            stats.forward_passes += 1
            latent_cur = lat_out

            masked_scores = scores[0].masked_fill(~open_pos, -1.0)
            commit_mask = open_pos & (masked_scores >= threshold)
            if not bool(commit_mask.any()):
                commit_mask[int(masked_scores.argmax().item())] = True

            k = int(commit_mask.sum().item())
            xt[0, commit_mask] = drawn[0, commit_mask]
            frozen[commit_mask] = True
            step += k
            n_open -= k
            stats.verify_iters += 1
            stats.total_accepted += k

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start, stop = max(p_len, lo) - lo, min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    stats.tokens = len(generated)
    stats.elapsed_s = time.time() - t0
    return generated, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark a custom Basil-1B confidence-threshold sampler")
    ap.add_argument("--ckpt", default="Rhine-AI/basil-1b")
    ap.add_argument("--precision", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--prompt",
        default="A store sells apples for $2 and oranges for $3. If Alice buys 7 fruits for $17, how many apples did she buy?",
    )
    args = ap.parse_args()

    inf = load_basil_checkpoint(args.ckpt, device="cuda")
    engine = SigmaFastBlockEngine(inf, max_seq=2048, buckets=(1, 4, 8, 12), precision=args.precision)
    prompt_ids = inf.build_prompt(args.prompt, args.max_new_tokens, think=True)

    # Warmup CUDA graphs
    generate(engine, prompt_ids, mode="stepwise", max_new_tokens=64, seed=args.seed)
    torch.cuda.synchronize()

    for label in (f"custom_thresh({args.threshold:.2f})", "stepwise", "gated_of"):
        torch.cuda.synchronize()
        if label.startswith("custom"):
            toks, st = generate_confidence_threshold(
                engine, prompt_ids, threshold=args.threshold, max_new_tokens=args.max_new_tokens, seed=args.seed
            )
            text = inf.decode(toks, skip_special_tokens=False)
        else:
            text, st = generate(engine, prompt_ids, mode=label, max_new_tokens=args.max_new_tokens, seed=args.seed)
        torch.cuda.synchronize()
        print(f"[{label:20s}] {st.tokens:4d} tok | {st.tps:7.1f} tok/s | TPF={st.tpf:.2f} | {st.elapsed_s*1000:.0f} ms")
        print(text[:300].replace("\n", " ") + ("\n..." if len(text) > 300 else "") + "\n")


if __name__ == "__main__":
    main()
