# Standalone Experiments & Recipes

Self-contained, reproducible recipes for fine-tuning, LoRA adaptation, RLVR, temporal self-distillation, custom decoding, checkpoint analysis, and full benchmark evaluation on **Basil-1B**.

## Recipes Overview

| Recipe | What it demonstrates | Entry point | Starting checkpoint |
|---|---|---|---|
| [1. Single-GPU SFT](#1-single-gpu-sft) | Fine-tune Basil-1B weights on a custom JSONL dataset | `basil-sft` | `Rhine-AI/basil-1b` |
| [2. LoRA fine-tuning](#2-lora-fine-tuning) | Parameter-efficient dual-mode adaptation + weight souping | `basil-sft` | `Rhine-AI/basil-1b-checkpoints/sft/step-39400` |
| [3. RL on GSM8K](#3-rl-on-gsm8k) | Clipped GDSD RLVR with exact math verification | `basil-rl-train` | `Rhine-AI/basil-1b` *(or `sft`)* |
| [4. On-policy self-distillation](#4-on-policy-self-distillation-tsd) | Record stepwise rollouts and distill into faster parallel steps | `basil-tsd` | `Rhine-AI/basil-1b` |
| [5. Custom sampler](#5-custom-sampler) | Implement and benchmark a custom block-32 decoder | [`custom_sampler.py`](custom_sampler.py) | `Rhine-AI/basil-1b` |
| [6. Checkpoint analysis](#6-checkpoint-analysis) | Track pretraining ELBO & SFT accuracy across tokens | `basil-infer` / `eval_launch.py` | `Rhine-AI/basil-1b-checkpoints` |
| [7. Benchmark evaluation](#7-benchmark-evaluation) | Reproduce official GSM8K / MATH-500 / MBPP / HumanEval runs | `eval_launch.py` / `basil-infer` | `Rhine-AI/basil-1b` / `basil-1b-tsd` |

**Prerequisites:** All post-training recipes (`basil-sft`, `basil-rl-train`, `basil-tsd`) use the `rl` extra:
```bash
uv sync --extra rl
```
Full-scale pretraining/SFT (`tokens_per_step = 262,144`) uses `uv sync --extra train` (see [FINETUNING.md](../src/basil_train/FINETUNING.md)).

---

## 1. Single-GPU SFT

Fine-tune all backbone weights (`--scope full` or `--scope full_core`) on your own `{"problem", "text", "think"}` JSONL using canonical block-aligned DUO-ELBO (`basil-sft` runs on 1 GPU directly without `torchrun`).

- **Starting checkpoint:** `Rhine-AI/basil-1b`
- **Dataset prep (optional example using public Stage-2 dual-mode mix):**
  ```bash
  uv run --extra rl python src/rl/scripts/prepare_data.py \
      --stages stage2 --commercial-only --limit 4000 --out-dir data/sft_custom
  ```
- **Exact command (1 GPU):**
  ```bash
  CUDA_VISIBLE_DEVICES=0 uv run --extra rl basil-sft \
      --ckpt Rhine-AI/basil-1b \
      --data data/sft_custom/stage2_dual_mode_sft.jsonl \
      --out-dir outputs/exp_single_gpu_sft \
      --scope full \
      --lr 2e-5 \
      --steps 200 \
      --grad-accum 8 \
      --max-len 1536 \
      --soup-scale 0.0 \
      --save-full-ckpt
  ```
- **Training configuration:** AdamW (`betas=(0.9, 0.95)`, `wd=0.01`), `lr=2e-5` (20-step warmup, cosine decay to `0.1×`), `grad_accum=8`, `ema_decay=0.99`, `max_len=1536`.
- **Expected GPU memory:** *Not yet profiled standalone on 1 GPU; benchmark with [`bench_posttrain_cost.py`](bench_posttrain_cost.py).* (`fp32` training weights + AdamW states + BF16 autocast activations fit within a single 80–141 GB data-center GPU; use `--scope full_core` or LoRA below for smaller GPUs.)
- **Approximate runtime:** *To measure on 1 GPU for your dataset length (`steps=200`, `grad_accum=8`).*
- **Before-and-after evaluation results:** Recipe template (custom dataset — run [Recipe 7](#7-benchmark-evaluation) on `Rhine-AI/basil-1b` vs. `outputs/exp_single_gpu_sft/ckpt_ema_step-200`).
- **Resulting checkpoint:** `outputs/exp_single_gpu_sft/ckpt_ema_step-200/` (`config.json`, `model.safetensors`, `tokenizer/`) and compact delta `outputs/exp_single_gpu_sft/delta_ema_step-200.pt`.

---

## 2. LoRA Fine-Tuning

Parameter-efficient dual-mode DUO-ELBO fine-tuning (`LoRA-128`, `alpha=64`) targeting `attn_qkv`, `attn_out`, `mlp.0`, and `mlp.2` (`src/rl/lora.py`), optionally exporting a linear checkpoint soup (`--soup-scale 0.75`) that folds adapters cleanly back into the base weights.

- **Starting checkpoint:** Stage-1 GSM8K RL (or `Rhine-AI/basil-1b` / `Rhine-AI/basil-1b-checkpoints/sft/step-39400`)
- **Dataset prep (`40,400` dual-mode traces, or `--commercial-only`):**
  ```bash
  uv run --extra rl python src/rl/scripts/prepare_data.py \
      --stages stage2 --out-dir data/rl_exp
  ```
- **Exact commands:**
  - **Multi-GPU (Basil-1B Stage 2 paper config, 6 GPUs):**
    ```bash
    torchrun --nproc_per_node=6 -m rl.train_sft \
        --config src/rl/configs/sft_dual_mode.json \
        --ckpt outputs/exp_gsm8k_rl/ckpt_ema_step-54 \
        --data data/rl_exp/stage2_dual_mode_sft.jsonl \
        --out-dir outputs/exp_lora_sft \
        --save-full-ckpt
    ```
  - **Single-GPU affordable run:**
    ```bash
    CUDA_VISIBLE_DEVICES=0 uv run --extra rl basil-sft \
        --config src/rl/configs/sft_dual_mode.json \
        --ckpt Rhine-AI/basil-1b \
        --data data/rl_exp/stage2_dual_mode_sft.jsonl \
        --out-dir outputs/exp_lora_sft_1gpu \
        --grad-accum 12 --steps 200 --save-full-ckpt
    ```
- **Training configuration (`src/rl/configs/sft_dual_mode.json`):** `--scope lora128` (`r=128`, `alpha=64.0`), `lr=7.5e-5`, `warmup_steps=20`, `weight_decay=0.01`, `steps=600`, `grad_accum=12`, `max_len=1536`, `ema_decay=0.99`, `soup_scale=0.75`.
- **Expected GPU memory:** *1-GPU peak VRAM to measure via [`bench_posttrain_cost.py`](bench_posttrain_cost.py).* (Freezes base weights and optimizes only LoRA `A/B` matrices in `fp32`, sharply reducing optimizer-state memory vs. full FT.)
- **Approximate runtime:** Measured Stage 2 (`600` steps on `6× H200`): **`~0.17–0.25 h` wall (`~1.0–1.5 GPU-h`)**.
- **Before-and-after evaluation results (Stage 2 `Basil 1B-Dual` paper transition on `6× H200`, stepwise BF16):**
  - Before (`GSM8K RL`): MATH-500 think `40.0%`, MATH-500 no-think `40.9%`, Science Avg4 `14.57%`, 130k Base ELBO `1.7599`.
  - After (`Basil 1B-Dual`, `0.75×` soup): MATH-500 think **`44.50%`**, Science Avg4 **`24.07%`**, Code Avg4 `36.62%`, GSM8K `71.51%`, 130k Base ELBO **`1.6805`**.
- **Resulting checkpoint / adapter:**
  - Compact folded EMA delta (`1.9 GB` BF16): `outputs/exp_lora_sft/delta_ema_step-600.pt`
  - Merged soup checkpoint (`0.75×`): `outputs/exp_lora_sft/ckpt_soup_0.75/` (or `ckpt_ema_step-600/` if `--soup-scale 0`).

---

## 3. RL on GSM8K

On-policy verifiable-reward RL using **Clipped GDSD** (`src/rl/gdsd.py`, `train_rl.py`): dynamic `2.5×` prompt oversampling (discarding all-correct and all-wrong groups), leave-one-out group advantages, `fp32` seeded DUO-ELBO scoring ($M=2$ MC draws, $\mu=4$ inner epochs), length-normalized clipping (`clip_len_ref=200`, $\epsilon=0.2$), and per-token KL regularization ($\beta=0.167$).

- **Starting checkpoint:** `Rhine-AI/basil-1b-checkpoints/sft/step-39400` *(or `Basil 1B-SFT` / `Rhine-AI/basil-1b`)*
- **Dataset prep (`openai/gsm8k` train, automatically decontaminated):**
  ```bash
  uv run --extra rl python src/rl/scripts/prepare_data.py --stages stage1 --out-dir data/rl_exp
  ```
- **Exact command (`src/rl/configs/rl_math_gsm8k.json`, 8 GPUs; use `CUDA_VISIBLE_DEVICES=0 basil-rl-train ...` for 1 GPU):**
  ```bash
  torchrun --nproc_per_node=8 -m rl.train_rl \
      --config src/rl/configs/rl_math_gsm8k.json \
      --ckpt Rhine-AI/basil-1b \
      --data data/rl_exp/stage1_gsm8k_rl.jsonl \
      --out-dir outputs/exp_gsm8k_rl \
      --save-full-ckpt
  ```
- **Training configuration (`rl_math_gsm8k.json`):** `steps=54`, `prompts_per_step=32`, `group_size=8`, `oversample_factor=2.5`, `max_new_tokens=512`, `lr=1e-6`, `warmup_steps=5`, `mu=4`, `mc=2`, `eps_low=0.2`, `eps_high=0.2`, `clip_len_ref=200`, `beta=0.167`, `kl_mode="per_token"`, `score_precision="fp32"`, `ema_decay=0.92`.
- **Expected GPU memory:** Holds both an `fp32` master policy (with activation checkpointing) and a synced `bf16` CUDA-graphed rollout engine; use `--lora-rank 128` or `--microbatch 2 --rollout-slots 16` on smaller GPUs. *(Exact 1-GPU peak VRAM not yet logged separately.)*
- **Approximate runtime:** Measured Stage 1 (`54` steps, `276,480` rollouts, `8× H200`): **`3.60 h` wall (`28.8 GPU-h`)**.
- **Before-and-after evaluation results (Stage 1 GSM8K RL paper run, stepwise BF16):**
  - Before (`Basil 1B-SFT`): GSM8K **`67.6%`**, MATH-500 think **`37.4%`**, 130k Base ELBO `1.6600` (EMA).
  - After (`GSM8K RL` `step-54`): GSM8K **`74.1%`** (`+6.5 pp`), MATH-500 think **`40.0%`** (`+2.6 pp`), MATH-500 no-think `40.90%`.
- **Resulting checkpoint / delta:** `outputs/exp_gsm8k_rl/delta_ema_step-54.pt` and `outputs/exp_gsm8k_rl/ckpt_ema_step-54/`.

---

## 4. On-Policy Self-Distillation (TSD)

Generates verified, closed stepwise rollouts (`commit_k=1`) from `Basil-1B`, caches commit-time top-`K` (`K=8`) teacher probabilities, and distills them back into three stratified earlier trajectory bands via top-`K` Jensen-Shannon divergence with a paired-seed reverse-KL anchor (`src/rl/train_tsd.py`).

- **Starting checkpoint:** `Rhine-AI/basil-1b`
- **Dataset prep (mixed Math + Code + STEM verifiable prompt pool):**
  ```bash
  uv run --extra rl python src/rl/scripts/prepare_data.py \
      --stages stage3_math,stage3_code,stage3_stem,tsd --commercial-only --out-dir data/rl_exp
  ```
- **Exact command (`src/rl/configs/tsd_distill.json`, 6 GPUs; or `CUDA_VISIBLE_DEVICES=0 basil-tsd ...` on 1 GPU):**
  ```bash
  torchrun --nproc_per_node=6 -m rl.train_tsd \
      --config src/rl/configs/tsd_distill.json \
      --ckpt Rhine-AI/basil-1b \
      --data data/rl_exp/stage5_tsd_prompts.jsonl \
      --out-dir outputs/exp_tsd \
      --save-full-ckpt
  ```
- **Training configuration (`tsd_distill.json`):** `rounds=1`, `steps_per_round=50`, `rollouts_per_round=64`, `think_frac=0.75`, `max_new_tokens_think=1024`, `max_new_tokens_nothink=512`, `max_seq_len=1536`, `grad_accum=2`, `top_k=8`, `jsd_beta=0.5`, `beta_kl=0.05`, `lr=3e-6`, `ema_decay=0.95`.
- **Expected GPU memory:** Student model + frozen `Basil-1B` reference + `TracedFastEngine` (1–2 GB KV cache); fits comfortably in standard H200 / A100-80GB memory.
- **Approximate runtime:** Measured Stage 5 (`1` round / `50` steps on `6× H200`): **`242.4 s` (`4.04 min` wall = `0.404 GPU-h`, including `104.3 s` rollout generation)**.
- **Before-and-after evaluation results (Stage 5 paper run, 1× H200, `bs=1`, full 2,483-Q suite, 4k MATH-500 budget):**
  - Before (`Basil-1B` BF16 `stepwise` / `lossless` / FP8 `gated_of`): `49.68% @ 397 tok/s` / `49.91% @ 651 tok/s` / `49.71% @ 1,185 tok/s`, Base ELBO `1.7243`.
  - After (`Basil-1B-TSD` BF16 `prefix_eb` / FP8 `gated_of` / FP8 `self_of`): **`50.18% @ 898 tok/s`** (`50.93% @ 903 tok/s` at 2k) / **`48.68% @ 1,318 tok/s`** / **`47.10% @ 1,459 tok/s`**, Base ELBO **`1.7271` (`+0.0028` nats)**.
- **Resulting checkpoint / delta:** `outputs/exp_tsd/tsd_ema_r1_step50.pt` and `outputs/exp_tsd/ckpt_tsd_step-50/`.

---

## 5. Custom Sampler

Implement any block-32 denoising/commit rule on top of `SigmaFastBlockEngine` (`src/basil_infer/fast_engine.py`) without modifying engine kernels. [`experiments/custom_sampler.py`](custom_sampler.py) implements a **confidence-threshold parallel sampler** (commits every open slot above probability `tau` in parallel, falling back to top-1) and benchmarks it side-by-side against `stepwise` and `gated_of`.

- **Starting checkpoint:** `Rhine-AI/basil-1b` (or `Rhine-AI/basil-1b-tsd`)
- **Exact command (1 GPU):**
  ```bash
  CUDA_VISIBLE_DEVICES=0 uv run python experiments/custom_sampler.py \
      --ckpt Rhine-AI/basil-1b \
      --precision bf16 \
      --threshold 0.90 \
      --max-new-tokens 512
  ```
- **Expected GPU memory:** **`3.4–3.6 GB`** (BF16 `max_memory_reserved` at `bs=1` up to `4,608` context).
- **Approximate runtime:** **~5–15 seconds** (first-run Triton warmup + 2 demo prompts).
- **Configuration & output:** Prints tokens/sec, tokens/forward (`TPF`), and generated text for `custom_thresh(0.90)`, `stepwise`, and `gated_of` on the exact same seeded prompt (no checkpoint written).

---

## 6. Checkpoint Analysis

Study representation learning, ELBO scaling, and reasoning emergence across all 19 intermediate snapshots in [`Rhine-AI/basil-1b-checkpoints`](https://huggingface.co/Rhine-AI/basil-1b-checkpoints) (`pretrain/step-4860` → `step-41700` and `sft/step-4880` → `step-39400`).

- **Starting checkpoints:** `Rhine-AI/basil-1b-checkpoints/{pretrain,sft}/step-<N>`
- **Exact commands:**
  - **Inference / qualitative sweep on any step folder:**
    ```bash
    for step in 4880 14620 24360 34120 39400; do
        CUDA_VISIBLE_DEVICES=0 uv run basil-infer \
            --ckpt Rhine-AI/basil-1b-checkpoints/sft/step-${step} \
            --mode stepwise --precision bf16 --no-think \
            --prompt "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the remainder for \$2 each. How much does she make daily?"
    done
    ```
  - **Full `lm-eval` benchmark sweep on an intermediate checkpoint** (via `src/basil_train/scripts/eval_launch.py`, after `uv sync --extra train --group eval`):
    ```bash
    uv run --extra train --group eval python src/basil_train/scripts/eval_launch.py \
        src/basil_train/configs/eval/example.toml \
        --set model.checkpoint=Rhine-AI/basil-1b-checkpoints/sft/step-34120 \
        --set eval.tasks='["gsm8k","math500"]' \
        --set inference.think=false --set eval.shards=1 --set eval.gpus='[0]'
    ```
- **Expected GPU memory & runtime:** **`~3.5 GB` VRAM** for single-prompt `basil-infer` (~10s/step); full GSM8K + MATH-500 takes **~10–15 min** on 1 H200 with continuous batching (`batch_size=32`).
- **Measured trajectory across checkpoints (`DecodeEngine`, `commit_k=1`, EMA weights, no-think):**

  | Stage / Checkpoint | Step | Cumulative Tokens | 130k Base ELBO (EMA) | GSM8K (`no-think`) | MATH-500 (`no-think`) |
  |---|---:|---:|---:|---:|---:|
  | Pretrain decay *(end)* | `41,700` | `43.0B` *(pretrain)* | `1.3183` | `0.00%` | `0.60%` |
  | SFT stable | `4,880` | `5.0B` *(SFT)* | `1.4955` | `30.48%` | `18.20%` |
  | SFT stable | `14,620` | `15.0B` *(SFT)* | `1.5716` | `41.39%` | `24.50%` |
  | SFT stable | `24,360` | `25.0B` *(SFT)* | `1.6324` | `46.93%` | `27.40%` |
  | SFT stable *(end)* | `34,120` | `35.0B` *(SFT)* | `1.6803` | `51.55%` | `28.00%` |
  | **`Basil-Long`** *(SFT decay)* | `39,400` | `40.4B` *(SFT)* | `1.6925` | `54.36%` | `27.70%` |
  | **`Basil-Short`** *(short decay)* | `39,400` | `40.5B` *(SFT)* | `1.6446` | **`68.08%`** | **`35.00%`** |
  | **`Basil 1B-SFT`** *(+ science)* | `43,190` | `44.2B` *(SFT)* | `1.6600` | **`69.37%`** | **`37.70%`** |

---

## 7. Benchmark Evaluation

Reproduce the official test-suite numbers (`GSM8K` 1,319 · `MATH-500` 500 · `MBPP` 500 · `HumanEval` 164).

- **Starting checkpoints:** `Rhine-AI/basil-1b`, `Rhine-AI/basil-1b-tsd`
- **Exact commands:**
  - **Training/stepwise evaluation harness (`lm-eval`, BF16, batched `DecodeEngine`):**
    ```bash
    uv sync --extra train --group eval

    # Reasoning & STEM benchmarks (8 GPUs, sharded)
    uv run --extra train --group eval python src/basil_train/scripts/eval_launch.py \
        src/basil_train/configs/eval/final.toml \
        --set model.checkpoint=Rhine-AI/basil-1b

    # Code benchmarks (HumanEval + MBPP)
    uv run --extra train --group eval python src/basil_train/scripts/eval_launch.py \
        src/basil_train/configs/eval/final_code.toml \
        --set model.checkpoint=Rhine-AI/basil-1b
    ```
  - **Fast single-GPU inference & throughput checks (`basil-infer`, `bs=1` or continuous batching):**
    ```bash
    # Balanced FP8 Gated-OF (bs=1)
    CUDA_VISIBLE_DEVICES=0 uv run basil-infer --ckpt Rhine-AI/basil-1b --mode gated_of --precision fp8

    # Peak BF16 accuracy with TSD (bs=1)
    CUDA_VISIBLE_DEVICES=0 uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode prefix_eb --precision bf16

    # Continuous batching throughput (bs=64)
    CUDA_VISIBLE_DEVICES=0 uv run basil-infer --ckpt Rhine-AI/basil-1b --batch-size 64 --batched-mode eb_t030 --precision fp8
    ```
- **Expected GPU memory:** **`3.6–4.2 GB`** (`bs=1` up to `4,608` context on `basil-infer`), **`~15–40 GB`** for `eval_launch.py` (`batch_size=32`, 4k context).
- **Verified reference results (`1× H200`, `bs=1`, 4k MATH-500 / 1k others):**
  - `Basil-1B` (`gated_of`, FP8): GSM8K `71.6%`, MATH-500 `47.6%`, MBPP `37.0%`, HumanEval `42.7%` → **`49.71%`** avg @ **`1,185 tok/s`**.
  - `Basil-1B` (`lossless`, FP8): GSM8K `73.5%`, MATH-500 `46.0%`, MBPP `35.2%`, HumanEval `45.1%` → **`49.97%`** avg @ **`749 tok/s`**.
  - `Basil-1B-TSD` (`prefix_eb`, BF16): GSM8K `73.5%`, MATH-500 `46.2%`, MBPP `37.0%`, HumanEval `47.0%` → **`50.93%`** avg @ **`903 tok/s`**.

---

## Post-Training Cost Comparison (`Basil-1B` vs. 7B–8B DLMs)

To measure **SFT time, Peak VRAM, Rollout throughput, and GPU-hours** under identical conditions (fixed `1× H200`, `seq_len=1536`, distinguishing **Full fine-tuning** vs. **LoRA `r=128`**), run:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra rl python experiments/bench_posttrain_cost.py --mode all
```

### Current Verified Baselines vs. Unmeasured Cells

> **Note:** On our multi-GPU cluster all GPUs are currently occupied, so the unified `1× H200` side-by-side SFT benchmark across `LLaDA-8B`, `Dream-7B`, and `Sumi-7B` has not been executed yet (`To measure`). Verified numbers already measured in our `1× H200` / `6×–8× H200` runs are filled in below without extrapolation.

| Model | Params | Setup (`Full FT` vs. `LoRA`) | SFT Time | Peak VRAM | Rollout Throughput (`bs=1` / `bs=64`) | Post-Training GPU-Hours (Measured Stages) |
|---|---:|---|---|---|---|---|
| **`Basil-1B`** | `1.0B` | **LoRA (`r=128`)** (`Stage 2`, `600` steps, `grad_accum=12`, `ctx=1536`) | **`~0.17–0.25 h`** *(wall on `6× H200`)* | *To measure (`1× H200`)* | **`651–1,459 tok/s`** (`bs=1`) / **`11,283–13,460 tok/s`** (`bs=64`) | **`~1.0–1.5 GPU-h`** *(SFT)* · **`0.40 GPU-h`** *(TSD, full FT)* |
| **`Basil-1B`** | `1.0B` | **Full FT RL** (`Stage 1` GSM8K, `54` steps, `276k` rollouts, `8× H200`) | — | *To measure (`1× H200`)* *(inference `3.4–4.2 GB`)* | **`651–1,459 tok/s`** (`bs=1`) / **`11,283–13,460 tok/s`** (`bs=64`) | **`28.8 GPU-h`** *(GSM8K RL)* · **`27.2 GPU-h`** *(STEM RL)* |
| **`LLaDA-8B`** | `8.0B` | Full FT / LoRA (`GSAI-ML/LLaDA-8B-Instruct`) | *To measure* | *To measure* | **`148–164 tok/s`** (`bs=1`, BF16 / Fast-dLLM) | *To measure* |
| **`Dream-7B`** | `7.6B` | Full FT / LoRA (`Dream-org/Dream-v0-Instruct-7B`) | *To measure* | *To measure* | **`96 tok/s`** (`bs=1`, BF16 Fast-dLLM) | *To measure* |
| **`Sumi-7B`** | `7.0B` | Full FT / LoRA (`tohoku-nlp/sumi-7b`) | *To measure* | *To measure* | *To measure* | *To measure* |
