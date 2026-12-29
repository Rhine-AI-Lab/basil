#!/usr/bin/env python3
"""Benchmark SFT time, Peak VRAM, Rollout Throughput, and Extrapolated GPU-Hours
under comparable single-GPU settings (`1× H200`, `seq_len=1536`, BF16 weights / AMP)
for Basil-1B (Full FT vs LoRA-128) and external diffusion LMs (`LLaDA-8B`, `Dream-7B`, `Sumi-7B`).

Run on an idle GPU:
  CUDA_VISIBLE_DEVICES=0 uv run --extra rl python experiments/bench_posttrain_cost.py --mode all
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch


def bench_basil_sft(scope: str, ckpt: str = "Rhine-AI/basil-1b", seq_len: int = 1536, steps: int = 20, grad_accum: int = 4) -> dict:
    from rl.lora import apply_lora
    from rl.model import IGNORE_INDEX, load_basil_checkpoint

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, tok, _ = load_basil_checkpoint(ckpt, device="cuda", dtype=torch.bfloat16)
    model.eval()
    bs = model.model_args.block_size

    if scope == "lora128":
        trainable = apply_lora(model, rank=128, alpha=64.0)
    elif scope == "full":
        trainable = [p for n, p in model.named_parameters() if not n.endswith("rotary_emb.inv_freq")]
        for p in trainable:
            p.requires_grad_(True)
    else:
        raise ValueError(scope)

    opt = torch.optim.AdamW(trainable, lr=3e-5, betas=(0.9, 0.95), weight_decay=0.01)
    tokens = torch.randint(100, 1000, (1, seq_len), device="cuda")
    labels = tokens.clone()
    labels[:, : seq_len // 2] = IGNORE_INDEX
    doc_ids = torch.zeros_like(tokens)
    dmask = torch.ones_like(tokens, dtype=torch.bool)
    dmask[:, : seq_len // 2] = False
    t_blocks = torch.full((1, seq_len // bs), 0.5, device="cuda")

    # 2-step warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.forward_duo_elbo(tokens, labels=labels, doc_ids=doc_ids, diffusion_mask=dmask, t_blocks=t_blocks)["loss"]
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_duo_elbo(tokens, labels=labels, doc_ids=doc_ids, diffusion_mask=dmask, t_blocks=t_blocks)["loss"] / grad_accum
            loss.backward()
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    step_s = elapsed / steps

    del opt, model, trainable
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": "Basil-1B",
        "scope": scope,
        "seq_len": seq_len,
        "steps_timed": steps,
        "grad_accum": grad_accum,
        "sec_per_step": round(step_s, 3),
        "sft_600steps_min": round(step_s * 600 / 60.0, 2),
        "gpu_hours_600steps": round(step_s * 600 / 3600.0, 3),
        "peak_vram_gb": round(peak_gb, 2),
    }


def bench_hf_dlm_sft(repo_id: str, scope: str, seq_len: int = 1536, steps: int = 20, grad_accum: int = 4) -> dict:
    from transformers import AutoModel, AutoModelForCausalLM

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    except Exception:
        model = AutoModel.from_pretrained(repo_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")

    if scope == "lora128":
        for p in model.parameters():
            p.requires_grad_(False)
        from rl.lora import LoRALinear
        trainable = []
        target_names = (
            "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj",
            "attn_out", "out_proj", "gate_proj", "up_proj", "down_proj", "ff_proj", "ff_out",
        )
        for mod in model.modules():
            for attr in target_names:
                sub = getattr(mod, attr, None)
                if isinstance(sub, torch.nn.Linear):
                    wrapped = LoRALinear(sub, rank=128, alpha=64.0)
                    setattr(mod, attr, wrapped)
                    trainable += [wrapped.lora_A, wrapped.lora_B]
        if not trainable:
            raise RuntimeError(f"No matching Linear projections found in {repo_id} for LoRA wrapping")
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(trainable, lr=3e-5, betas=(0.9, 0.95), weight_decay=0.01)
    input_ids = torch.randint(100, 1000, (1, seq_len), device="cuda")

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids)
                logits = out.logits if hasattr(out, "logits") else out[0]
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1)) / grad_accum
            loss.backward()
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    step_s = elapsed / steps

    del opt, model, trainable
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": repo_id,
        "scope": scope,
        "seq_len": seq_len,
        "steps_timed": steps,
        "grad_accum": grad_accum,
        "sec_per_step": round(step_s, 3),
        "sft_600steps_min": round(step_s * 600 / 60.0, 2),
        "gpu_hours_600steps": round(step_s * 600 / 3600.0, 3),
        "peak_vram_gb": round(peak_gb, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-GPU comparable post-training SFT cost benchmark")
    ap.add_argument("--mode", choices=["basil", "all"], default="all")
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--out", default="outputs/bench_posttrain_cost.json")
    args = ap.parse_args()

    results = []
    for scope in ("lora128", "full"):
        res = bench_basil_sft(scope, seq_len=args.seq_len, steps=args.steps, grad_accum=args.grad_accum)
        print(json.dumps(res), flush=True)
        results.append(res)

    if args.mode == "all":
        for repo in ("GSAI-ML/LLaDA-8B-Instruct", "Dream-org/Dream-v0-Instruct-7B", "tohoku-nlp/sumi-7b"):
            for scope in ("lora128", "full"):
                try:
                    res = bench_hf_dlm_sft(repo, scope, seq_len=args.seq_len, steps=args.steps, grad_accum=args.grad_accum)
                except Exception as e:
                    res = {"model": repo, "scope": scope, "error": str(e)}
                print(json.dumps(res), flush=True)
                results.append(res)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved results -> {out_p}")


if __name__ == "__main__":
    main()
