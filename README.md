# Basil-1B

Fast, self-contained Triton + CUDA-Graph inference suite for **Basil-1B** — a 1B-parameter looped uniform-state block-diffusion language model (`block_size=32`, 14 physical DiT layers with 4× recurrent looping over layers 2–6, loophole self-conditioning) trained in **`~1.9 × 10²¹` FLOPs**.

- **Checkpoints (HuggingFace, auto-downloaded on first run):**
  - **[`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b)** — Base Post-Trained Basil-1B (`TSVM1`): recommended default (**`49.71%` @ `1,185 tok/s`**, lossless **`49.97%` @ `749 tok/s`**)
  - **[`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd)** — Temporal Self-Distillation (`TSD v1`): peak BF16 `prefix_eb` accuracy (**`50.93%` @ `903 tok/s`**) & peak FP8 speed (**`1,318–1,459 tok/s`**)
- **Zero training-framework dependencies:** pure `PyTorch` + `Triton` + `safetensors` + `tokenizers` + `huggingface-hub` (no TorchTitan, no FlashAttention-3, no custom C++ builds)

---

## Checkpoints: `basil-1b` (`TSVM1`) vs. `basil-1b-tsd` (`TSD v1`)

| Checkpoint | What It Is | When to Use It |
| :--- | :--- | :--- |
| **[`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b)** *(Base `TSVM1`)* | Standard post-trained Basil-1B built via orthogonal **Task-Singular-Vector Merging (TSVM)** of parallel Clipped-GDSD RL experts (Math, Code, STEM) on top of Stage-3 distillation. | **Default general-purpose checkpoint.** Highest lossless FP8 accuracy (`49.97% @ 749 tok/s`) and strongest balanced FP8 Gated-OF operating point (`49.71% @ 1,185 tok/s`). |
| **[`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd)** *(`TSD v1`)* | Trained on top of `Rhine-AI/basil-1b` using **Block-Wise Temporal Self-Distillation (`TSD`)** — distilling each block's commit-time top-$K$ teacher distribution to earlier denoising steps (top-$K$ $\text{JSD}_{0.5}$ + paired-seed frozen reverse-KL anchor on verified Math/Code/STEM rollouts). | **Speed-optimized / BF16 peak-accuracy checkpoint.** Sharpens early-step confidence to boost parallel acceptance by `+11–17%`, reaching **`1,318–1,459 tok/s`** in FP8 (`gated_of` / `self_of`, ~1 pp accuracy trade-off vs. `TSVM1`) and **`50.93% @ 903 tok/s`** in BF16 (`prefix_eb`). |

---

## Quickstart (`uv`)

```bash
git clone https://github.com/Rhine-AI-Lab/basil.git
cd basil
uv sync

# Recommended balanced point on Base Basil-1B (49.71% @ 1,185 tok/s FP8 on 1x H200)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode gated_of --precision fp8

# Lossless speculative on Base Basil-1B (49.97% FP8 @ 749 tok/s | 49.91% BF16 @ 651 tok/s)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode lossless --precision fp8

# Fastest provably lossless mode: Commutative Recombining Order-DAG (~807 tok/s FP8 / ~691 tok/s BF16)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode dag_order --precision fp8

# TSD v1: Peak BF16 accuracy (50.93% @ 903 tok/s) & max FP8 speed (1,318 / 1,459 tok/s)
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode prefix_eb --precision bf16
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode gated_of --precision fp8
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode self_of --precision fp8

# Continuous batching (bs=1..64; up to 13,460 tok/s FP8 at bs=64 on 1x H200)
uv run basil-infer --ckpt Rhine-AI/basil-1b --batch-size 8 --batched-mode eb_t030 --precision fp8

# Classic diffusion samplers (Ancestral uniform posterior & Rolling Entropy Sampling)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode ancestral --steps-per-block 32 --temperature 0.0
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode res --gamma 0.15 --min-shift 8
```

> **Precision note:** `--precision bf16` works on any modern CUDA GPU. `--precision fp8` uses Hopper/Blackwell (`SM90+`) static per-tensor `float8_e4m3fn` (`torch._scaled_mm`) while keeping `lm_head` in `BF16` for zero quantization accuracy loss.

---

## Reproducing Every Curve Point (`1× H200`, `bs=1`, Full `2,483` Questions)

Evaluated on 100% full test splits — **GSM8K (`1,319`)**, **MATH-500 (`500`, `4k`)**, **MBPP (`500`)**, **HumanEval (`164`)**:

| Curve Operating Point | `--ckpt` | `--mode` | `--precision` | GSM8K | MATH-500 | MBPP | HumanEval | **Avg** | **tok/s** | **Corr/min** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| One token per pass | `Rhine-AI/basil-1b` | `stepwise` | `bf16` | ~73% | ~46% | ~35% | ~45% | ~50.00% | ~330 | 35 |
| Speculative (lossless) | `Rhine-AI/basil-1b` | `lossless` | `bf16` | 72.7% | 44.2% | 36.4% | 46.3% | 49.91% | 651 | 69 |
| Speculative (lossless) | `Rhine-AI/basil-1b` | `lossless` | `fp8` | 73.5% | 46.0% | 35.2% | 45.1% | **49.97%** | 749 | 78 |
| Gated-OF (0 free) | `Rhine-AI/basil-1b` | `gated_of_nofree` | `fp8` | 72.0% | **47.8%** | 34.2% | 45.1% | 49.78% | 1,111 | 120 |
| **Gated-OF + free (recommended)** | `Rhine-AI/basil-1b` | `gated_of` | `fp8` | 71.6% | 47.6% | **37.0%** | 42.7% | **49.71%** | **1,185** | **130** |
| **TSD Prefix-EB (peak acc)** | `Rhine-AI/basil-1b-tsd` | `prefix_eb` | `bf16` | **73.5%** | 46.2% | **37.0%** | **47.0%** | **50.93%** | **903** | 105 |
| **TSD Gated-OF + free** | `Rhine-AI/basil-1b-tsd` | `gated_of` | `fp8` | 70.8% | 45.2% | 34.2% | 44.5% | 48.68% | **1,318** | **147** |
| **TSD order-free** | `Rhine-AI/basil-1b-tsd` | `self_of` | `fp8` | 70.1% | 41.2% | 35.0% | 42.1% | 47.10% | **1,459** | **162** |

### Continuous Batching Throughput (`1× H200`)

| Batch Size | FP8 (`BF16 lm_head`) System / Per-Req | BF16 System / Per-Req |
| :---: | :---: | :---: |
| `bs = 1` | `1,292` / `1,292` tok/s | `1,073` / `1,073` tok/s |
| `bs = 8` | `7,261` / `908` tok/s | `6,457` / `807` tok/s |
| `bs = 32` | `11,880` / `371` tok/s | `10,275` / `321` tok/s |
| `bs = 64` | **`13,460`** / `210` tok/s | **`11,283`** / `176` tok/s |

---

## Python API

```python
from basil_infer import (
    ContinuousBatchedBasilEngine,
    DAG_PRESETS,
    SigmaFastBlockEngine,
    TreeSigmaFastBlockEngine,
    generate,
    generate_ancestral,
    generate_dag_tree,
    generate_res,
    load_basil_checkpoint,
)

# Auto-downloads from HuggingFace Hub (use "Rhine-AI/basil-1b" or "Rhine-AI/basil-1b-tsd")
inf = load_basil_checkpoint("Rhine-AI/basil-1b", device="cuda")

# 1. Fast bs=1 engine
engine = SigmaFastBlockEngine(inf, max_seq=4864, buckets=(1, 4, 8, 12), precision="fp8")
text, stats = generate(engine, "Solve 3x^2 - 7x + 2 = 0.", mode="gated_of")
print(f"{stats.tps:.1f} tok/s | TPF={stats.tpf:.2f}\n{text}")

# 2. Fastest lossless mode: Commutative Recombining Order-DAG
dag_engine = TreeSigmaFastBlockEngine(inf, max_seq=4864, buckets=(1, 4, 8, 12), precision="fp8")
text, dstats = generate_dag_tree(dag_engine, "Solve 3x^2 - 7x + 2 = 0.", **DAG_PRESETS["dag_order"])

# 3. Continuous batching (bs=1..64)
batched = ContinuousBatchedBasilEngine(inf, bs=8, max_seq=1536, precision="fp8")
texts, bstats = batched.generate_batch(["What is 17 * 23?"] * 16, mode="eb_t030")

# 4. Ancestral uniform-diffusion posterior & Rolling Entropy Sampling
text_anc, _ = generate_ancestral(inf, "What is 17 * 23?", steps_per_block=32, temperature=0.0)
text_res, _ = generate_res(inf, "What is 17 * 23?", gamma=0.15, min_shift=8)
```

---

## Repository Layout

```text
src/basil_infer/
├── model.py           # BasilConfig, BasilModel, BasilInference, X0KVCache, HF auto-download
├── dit.py             # Looped DiTBackbone (14 layers, 4x recurrent core, loophole self-conditioning)
├── formatting.py      # ChatTokenizer (think & no-think templates, block-aligned prompts)
├── fast_engine.py     # Triton Split-V softmax/entropy, Triton Split-K static-KV FlashDecoding, StaticFP8
├── samplers.py        # Stepwise, Lossless SSD, Prefix-EB, Gated-OF, Self-OF, Ancestral uniform posterior
├── dag_engine.py      # Commutative Recombining Order-DAG + Top-2 Token-Tree (Triton Split-V Top-2)
├── batched_engine.py  # Continuous-batching variable-KV-len Triton FlashAttention engine (bs=1..64)
├── res_sampler.py     # Rolling Entropy Sampling (RES, arXiv:2611.29066)
└── cli.py             # `basil-infer` CLI entrypoint
```
