# Basil-1B Post-Training (`basil-rl`)

Standalone post-training code for **[Basil-1B](https://huggingface.co/Rhine-AI/basil-1b)** and **[Basil-1B-TSD](https://huggingface.co/Rhine-AI/basil-1b-tsd)** (a 1B looped uniform-state block-diffusion LM, block size 32, 2 prelude + 5 core × 4 loops + 7 coda = 29 effective layers).

This package has no dependency on `basil-training`: it includes the looped DiT backbone, block-diffusion attention masks (FlexAttention + SDPA fallback), Triton DUO-ELBO kernel (with PyTorch fallback), continuous-batched CUDA-graphed rollout engine, and the five post-training stages below, reading and writing standard Hugging Face `safetensors` checkpoints.

**Related releases:**
- **Technical report:** [arXiv:2612.37545](https://arxiv.org/abs/2612.37545)
- **Inference engine:** [`Rhine-AI-Lab/basil`](https://github.com/Rhine-AI-Lab/basil)
- **Checkpoints:** [`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b) · [`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd)

---

## Pipeline Overview

```
Basil-1B-SFT
   │
   ├─► Stage 1: GSM8K Warm-Up RL                (Clipped GDSD, 512 tok, 54 steps)
   │      └─► basil-rl-train --config src/rl/configs/rl_math_gsm8k.json
   │
   ├─► Stage 2: Dual-Mode SFT + 0.75× Soup      (DUO-ELBO, LoRA-128, 600 steps)
   │      └─► basil-sft --config src/rl/configs/sft_dual_mode.json
   │
   ├─► Stage 3: Three Domain RL Experts         (Clipped GDSD)
   │      ├─► Math Expert  (2,048 tok, 100 steps) -> src/rl/configs/rl_expert_math.json
   │      ├─► Code Expert  (1,536 tok, sandbox)   -> src/rl/configs/rl_expert_code.json
   │      └─► STEM Expert  (1,024 tok, MCQ)       -> src/rl/configs/rl_expert_stem.json
   │
   ├─► Stage 4: SVD Polar Merge                 ──► Basil-1B
   │      └─► basil-merge --config src/rl/configs/merge_svd_polar.json
   │
   └─► Stage 5: Temporal Self-Distillation      ──► Basil-1B-TSD
          └─► basil-tsd --config src/rl/configs/tsd_distill.json
```

### Summary of Methods

1. **Clipped GDSD (`src/rl/gdsd.py`, `train_rl.py`):**
   - On-policy block-diffusion RLVR using the DUO-ELBO sequence score $S_\theta(x_0, x_t) = -\sum \text{ELBO}$ evaluated in `fp32` across $M = 2$ noise draws with $\mu = 4$ inner epochs.
   - `2.5×` prompt oversampling drops all-correct and all-wrong rollout groups before scoring.
   - Length-referenced ratio clipping (`clip_len_ref = 200`, $\epsilon = 0.2$) prevents premature clipping on long traces; a per-token squared-drift KL penalty ($\beta = 0.167$) anchors updates to the frozen reference.
2. **Verifiable Rewards (`src/rl/rewards.py`):**
   - **Math:** Last `\boxed{...}` after `</think>`, graded with `math_verify` and an exact numeric fallback.
   - **Code (`__CODE_IO__:` / `__CODE_FUNC__:`):** Last fenced Python block after `</think>`, executed in a resource-limited subprocess (`RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, timeout).
   - **STEM MCQ (`__MCQ__:<n>:<LETTER>`):** Exact choice-letter match after `</think>`.
3. **SVD Polar Merge (`src/rl/merge.py`):**
   - Naive addition of the three expert task vectors doubles update norms (`~1.9–2.0× ‖τ_math‖_F`) and collapses generation.
   - On the 56 2D backbone matrices (`attn_qkv`, `attn_out`, `mlp.0`, `mlp.2`), takes truncated SVDs with `(55%, 35%, 10%)` rank budgets for `(Math, Code, STEM)`, applies left/right polar orthogonalization, weights singular values `(1.0, 0.55, 0.30)`, and rescales each tensor to `0.95 × ‖τ_math‖_F`.
   - Sets the 67 conditioning/norm/loop-control tensors (`adaLN`, `loop_write`, `loophole_norm`, `sigma_map`, LayerNorm gains; `2.7%` of parameters) to `0.95 × τ_math`.
4. **Block-Wise Temporal Self-Distillation (`src/rl/train_tsd.py`):**
   - Distills commit-time top-`K` (`K = 8`) teacher distributions back to earlier denoising steps within each 32-token block using top-`K` Jensen-Shannon divergence across 3 stratified trajectory bands, regularized by a paired-seed reverse-KL anchor ($\beta_{\text{KL}} = 0.05$) to frozen `Basil-1B`.

---

## Installation

```bash
git clone https://github.com/Rhine-AI-Lab/basil-rl.git
cd basil-rl
pip install -e ".[math,dev]"
```

On CUDA GPUs with Triton installed, `basil-rl` uses the fused Triton DUO-ELBO kernel, FlexAttention masks, and CUDA-graphed rollouts. On CPU, pure-PyTorch fallbacks are used for testing.

---

## Quickstart

### 0. Prepare Data from Hugging Face

`src/rl/scripts/prepare_data.py` rebuilds the post-training and decay JSONL files directly from public Hugging Face datasets plus our synthetic/self-distilled trace splits in [`Rhine-AI/basil-1b-post-training-traces`](https://huggingface.co/datasets/Rhine-AI/basil-1b-post-training-traces), with automatic decontamination against GSM8K, MATH-500, HumanEval, and MBPP:

```bash
# Full post-training + decay data rebuild
python src/rl/scripts/prepare_data.py --stages all --out-dir data

# Exclude upstream CC BY-NC prompt sources (KodCode, SciQ) for commercial-only builds
python src/rl/scripts/prepare_data.py --stages all --commercial-only --out-dir data_commercial
```

### 1. Clipped GDSD RLVR (Math, Code, or STEM)

Each JSONL line has `{"problem": "...", "answer": "..."}`:
- **Math:** `"answer": "42"` (or LaTeX expression)
- **STEM MCQ:** `"answer": "__MCQ__:4:C"` (choice count + gold letter)
- **Code (unit tests):** `"answer": "__CODE_FUNC__:{\"prelude\": \"\", \"test\": \"assert f(2)==4\", \"call\": \"\"}"`
- **Code (stdin/stdout):** `"answer": "__CODE_IO__:{\"inputs\": [\"2 3\\n\"], \"outputs\": [\"5\\n\"]}"`

```bash
torchrun --nproc_per_node=8 -m rl.train_rl \
  --config src/rl/configs/rl_expert_math.json \
  --ckpt Rhine-AI/basil-1b \
  --data path/to/math_train.jsonl \
  --out-dir outputs/math_expert \
  --save-full-ckpt
```

### 2. Dual-Mode DUO-ELBO SFT

Each JSONL line has `{"problem": "...", "text": "<think>...</think>\n\n...", "think": true}` (or `"think": false` for direct mode):

```bash
torchrun --nproc_per_node=6 -m rl.train_sft \
  --config src/rl/configs/sft_dual_mode.json \
  --ckpt path/to/stage1_ckpt \
  --data path/to/dual_mode_sft.jsonl \
  --out-dir outputs/stage2_sft \
  --save-full-ckpt
```

### 3. SVD Polar Merge (`Basil-1B`)

Merges the three RL expert deltas onto the Stage 2 anchor in ~2.5 s on 1 GPU:

```bash
basil-merge \
  --config src/rl/configs/merge_svd_polar.json \
  --base-ckpt outputs/stage2_sft/ckpt_soup_0.75 \
  --experts \
    outputs/math_expert/delta_ema_step-100.pt \
    outputs/code_expert/delta_ema_step-32.pt \
    outputs/stem_expert/delta_ema_step-40.pt \
  --out-delta outputs/basil_1b_delta.pt \
  --out-ckpt outputs/basil-1b
```

### 4. Block-Wise Temporal Self-Distillation (`Basil-1B-TSD`)

```bash
torchrun --nproc_per_node=6 -m rl.train_tsd \
  --config src/rl/configs/tsd_distill.json \
  --ckpt Rhine-AI/basil-1b \
  --data path/to/mixed_math_code_stem.jsonl \
  --out-dir outputs/basil-1b-tsd \
  --save-full-ckpt
```

---

## Benchmarks (1× H200, Full Test Splits, 2,048 MATH-500 / 1,024 Others)

| Model / Decoder | GSM8K (`1,319`) | MATH-500 (`500`, 2k) | MBPP (`500`) | HumanEval (`164`) | 4-Task Avg | Avg tok/s |
|---|---:|---:|---:|---:|---:|---:|
| **Basil-1B** (`stepwise` BF16) | 72.4% | 46.5% | 34.0% | 45.3% | 49.54% | 394 |
| **Basil-1B** (`lossless` FP8) | **73.5%** | 45.8% | 35.2% | 45.1% | 49.91% | 738 |
| **Basil-1B** (`gated_of` FP8) | 71.6% | 45.6% | **37.0%** | 42.7% | 49.21% | 1,165 |
| **Basil-1B-TSD** (`prefix_eb` BF16) | 72.1% | 46.0% | 34.4% | **51.2%** | **50.93%** | 903 |
| **Basil-1B-TSD** (`gated_of` FP8) | 70.8% | 45.4% | 34.2% | 44.5% | 48.73% | 1,307 |
| **Basil-1B-TSD** (`self_of` FP8) | 70.1% | 45.0% | 35.0% | 42.1% | 48.05% | **1,419** |

---

## Running Tests

```bash
pytest -v
```

---

## Repository Structure

```
configs/                JSON configs for Stages 1–5
scripts/
  prepare_data.py       HF-only builder for decay & RL/SFT/TSD data pools
src/rl/
  dit.py                Standalone looped DiT backbone
  formatting.py         ChatTokenizer (<think>/</think> + block-32 alignment)
  mask.py               Block-diffusion attention masks (FlexAttention + SDPA)
  duo_loss.py           Fused Triton DUO-ELBO kernel + PyTorch fallback
  model.py              BasilModel, HF safetensors I/O, compact delta helpers
  fast_engine.py        Single-sequence Triton + CUDA-Graph engine
  batched_engine.py     Continuous-batched Triton + CUDA-Graph rollout engine
  engine.py             RolloutEngine (RL) + TracedFastEngine (TSD)
  lora.py               LoRA adapters & weight folding
  gdsd.py               Clipped GDSD, LOO/GRPO advantages, length-normalized clip
  rewards.py            Math, sandboxed Python Code, and STEM MCQ rewards
  policy.py             Two-copy BasilPolicy (fp32 train + synced bf16 rollouts)
  train_rl.py           Stage 1 & 3 DDP Clipped GDSD RLVR trainer
  train_sft.py          Stage 2 DDP Dual-Mode DUO-ELBO SFT trainer
  merge.py              Stage 4 SVD Polar Merge & soup
  train_tsd.py          Stage 5 DDP Block-Wise Temporal Self-Distillation trainer
tests/                  Unit tests for GDSD, rewards, LoRA/SVD merge, ELBO/Triton
```

## License

Apache 2.0. See [LICENSE](LICENSE).
