"""Minimal CLI for Basil-1B fast block-diffusion inference (all samplers + batching)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .batched_engine import ContinuousBatchedBasilEngine
from .dag_engine import DAG_PRESETS, TreeSigmaFastBlockEngine, generate_dag_tree
from .fast_engine import SigmaFastBlockEngine
from .model import load_basil_checkpoint
from .res_sampler import generate_res
from .samplers import DECODE_PRESETS, generate, generate_ancestral


_LOCAL_CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "basil-1b"
DEFAULT_CKPT = str(_LOCAL_CKPT) if (_LOCAL_CKPT / "model.safetensors").exists() else "Rhine-AI/basil-1b"
ALL_MODES = sorted(set(DECODE_PRESETS) | set(DAG_PRESETS) | {"ancestral", "res"})


def main() -> None:
    ap = argparse.ArgumentParser(description="Basil-1B Fast Block-Diffusion Inference Suite")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Local checkpoint dir, HuggingFace Hub repo ID (org/repo) or a folder of one (org/repo/path/to/folder)")
    ap.add_argument("--revision", default=None, help="Optional HuggingFace Hub revision/branch")
    ap.add_argument("--mode", choices=ALL_MODES, default="gated_of", help="Decoding algorithm / preset")
    ap.add_argument("--precision", choices=["bf16", "fp8"], default="bf16", help="bf16 (any GPU) or fp8 (Hopper SM90+)")
    ap.add_argument("--batch-size", type=int, default=1, help=">1 uses ContinuousBatchedBasilEngine (bs=1..64)")
    ap.add_argument("--batched-mode", choices=["stepwise", "eb_t015", "eb_t030", "eb_t050"], default="eb_t030")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-seq", type=int, default=4864)
    ap.add_argument("--steps-per-block", type=int, default=32, help="Passes per 32-token block (ancestral mode)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (ancestral / res)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p (ancestral / res)")
    ap.add_argument("--gamma", type=float, default=0.15, help="Entropy budget gamma (res mode)")
    ap.add_argument("--min-shift", type=int, default=8, help="Minimum rolling prefix shift (res mode)")
    ap.add_argument("--no-think", action="store_true", help="Use direct no-think mode")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile inside CUDA graphs")
    ap.add_argument("--kv-last-loop", action="store_true", help="Cache only the last core loop's K/V per physical layer (14 vs 29 slots)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default="", help="Prompt text (if omitted, runs built-in demo prompts)")
    args = ap.parse_args()

    t0 = time.time()
    inf = load_basil_checkpoint(args.ckpt, device="cuda", revision=args.revision)
    prompts = (
        [args.prompt]
        if args.prompt
        else [
            "A store sells apples for $2 and oranges for $3. If Alice buys 7 fruits for $17, how many apples did she buy?",
            "Write a clean Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` that checks if any two numbers are closer than `threshold`.",
        ]
    )

    if args.batch_size > 1:
        eng = ContinuousBatchedBasilEngine(
            inf, bs=args.batch_size, max_seq=args.max_seq,
            precision=args.precision, use_compile=not args.no_compile,
            kv_last_loop=args.kv_last_loop,
        )
        print(f"[basil-infer] Batched engine ready (bs={args.batch_size}, {args.precision}, {args.batched_mode}) in {time.time() - t0:.1f}s", flush=True)
        queue = [prompts[i % len(prompts)] for i in range(max(len(prompts), args.batch_size * 2))]
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        texts, st = eng.generate_batch(queue, max_new_tokens=args.max_new_tokens, mode=args.batched_mode, think=not args.no_think)
        print(f"\n[Batched bs={st.bs} | {st.n_prompts} prompts | {st.total_tokens} tok | sys={st.sys_tps:.1f} tok/s | steady={st.steady_sys_tps:.1f} tok/s ({st.per_req_tps:.1f}/req)]")
        print(f"\n--- Sample 1 ---\n{texts[0]}")
        return

    if args.mode in ("ancestral", "res"):
        print(f"[basil-infer] Loaded {args.ckpt} (bf16, mode={args.mode}) in {time.time() - t0:.1f}s", flush=True)
        for idx, prompt in enumerate(prompts, 1):
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            torch.cuda.synchronize()
            if args.mode == "ancestral":
                text, st = generate_ancestral(
                    inf, prompt, max_new_tokens=args.max_new_tokens,
                    steps_per_block=args.steps_per_block, temperature=args.temperature,
                    top_p=args.top_p, think=not args.no_think,
                )
            else:
                text, st = generate_res(
                    inf, prompt, max_new_tokens=args.max_new_tokens,
                    gamma=args.gamma, min_shift=args.min_shift,
                    temperature=args.temperature, top_p=args.top_p, think=not args.no_think,
                )
            torch.cuda.synchronize()
            print(f"\n=== Prompt {idx} ({args.mode}) ===\n{prompt}")
            print(f"\n--- Output ({st.tokens} tok | {st.tps:.1f} tok/s | TPF={st.tpf:.2f} | {st.elapsed_s*1000:.0f} ms) ---\n{text}")
        return

    if args.mode in DAG_PRESETS:
        engine = TreeSigmaFastBlockEngine(
            inf, max_seq=args.max_seq, buckets=(1, 4, 8, 12),
            precision=args.precision, use_compile=not args.no_compile,
            kv_last_loop=args.kv_last_loop,
        )
        print(f"[basil-infer] Tree/DAG engine ready ({args.precision}, mode={args.mode}) in {time.time() - t0:.1f}s", flush=True)
        _ = generate_dag_tree(engine, "What is 2 + 2?", max_new_tokens=64, think=not args.no_think, **DAG_PRESETS[args.mode])
        torch.cuda.synchronize()
        for idx, prompt in enumerate(prompts, 1):
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            torch.cuda.synchronize()
            text, st = generate_dag_tree(engine, prompt, max_new_tokens=args.max_new_tokens, think=not args.no_think, **DAG_PRESETS[args.mode])
            torch.cuda.synchronize()
            print(f"\n=== Prompt {idx} ({args.mode}) ===\n{prompt}")
            print(
                f"\n--- Output ({st.tokens} tok | {st.tps:.1f} tok/s | TPF={st.tpf:.2f} | acc/it={st.acc_per_iter:.2f} | "
                f"dag={st.order_dag_hits} rec={st.order_recombine_hits} tok2={st.token_branch_hits} | {st.elapsed_s*1000:.0f} ms) ---\n{text}"
            )
        return

    engine = SigmaFastBlockEngine(
        inf, max_seq=args.max_seq, buckets=(1, 4, 8, 12),
        precision=args.precision, use_compile=not args.no_compile,
        kv_last_loop=args.kv_last_loop,
    )
    print(f"[basil-infer] Engine ready ({args.precision}, mode={args.mode}) in {time.time() - t0:.1f}s", flush=True)
    _ = generate(engine, "What is 2 + 2?", mode=args.mode, max_new_tokens=64, think=not args.no_think)
    torch.cuda.synchronize()

    for idx, prompt in enumerate(prompts, 1):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.synchronize()
        text, st = generate(engine, prompt, mode=args.mode, max_new_tokens=args.max_new_tokens, think=not args.no_think, seed=args.seed)
        torch.cuda.synchronize()
        print(f"\n=== Prompt {idx} ({args.mode}) ===\n{prompt}")
        print(f"\n--- Output ({st.tokens} tok | {st.tps:.1f} tok/s | TPF={st.tpf:.2f} | acc/it={st.acc_per_iter:.2f} | {st.elapsed_s*1000:.0f} ms) ---\n{text}")


if __name__ == "__main__":
    main()
