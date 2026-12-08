# Basil-1B

Fast, self-contained Triton + CUDA-Graph inference engine for **Basil-1B** — a 1B-parameter looped uniform-state block-diffusion language model (`block_size=32`, 14 physical DiT layers with 4× recurrent looping over layers 2–6, loophole self-conditioning) trained in **`~1.9 × 10²¹` FLOPs**.

- **Weights (HuggingFace):** [`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b) (`2.00 GB` `bf16` safetensors, `TSD v1` checkpoint — auto-downloaded on first run)
- **Zero training-framework dependencies:** pure `PyTorch` + `Triton` + `safetensors` + `tokenizers` + `huggingface-hub` (no TorchTitan, no FlashAttention-3, no custom C++ builds)
- **Complete decoder suite:**
  - `prefix_eb` / `prefix_eb_t030` — Entropy-Bounded Prefix + Self-Speculative Decoding (peak BF16 accuracy: **`50.93%` @ `903 tok/s`**)
  - `gated_of` / `gated_of_strict` — Confidence/Entropy-Gated Order-Free SSD (**`1,318 tok/s`** FP8 with `BF16 lm_head`)
  - `dag_order` / `dag_tree` — Commutative Recombining Order-DAG + Top-2 Token-Tree (fastest provably lossless mode: **`807 tok/s`** FP8 / **`691 tok/s`** BF16)
  - `lossless` — Mix-Order Self-Speculative Decoding (`ssd_k4_mix`)
  - `self_of` — Unconstrained Order-Free SSD (**`1,459 tok/s`** FP8)
  - `stepwise` — Exact `commit_k=1` confidence-ordered block diffusion
  - `ancestral` — Official DUO uniform-state posterior sampling (`q(x_s | x_t, x_0)`)
  - `res` — Rolling Entropy Sampling (`arXiv:2611.29066`, simultaneous encode + denoise)
  - `--batch-size N` — Continuous slot-level batching via per-slot variable-KV-len Triton FlashAttention (**`13,460 tok/s`** FP8 / **`11,283 tok/s`** BF16 at `bs=64`)

---

## Quickstart (`uv`)

```bash
git clone https://github.com/Rhine-AI-Lab/basil.git
cd basil
uv sync

# Peak-accuracy BF16 (auto-downloads Rhine-AI/basil-1b from HuggingFace)
uv run basil-infer --mode prefix_eb --precision bf16

# Fast Hopper FP8 Gated Order-Free (~1,318 tok/s on 1x H200, BF16 lm_head)
uv run basil-infer --mode gated_of --precision fp8

# Fastest provably lossless mode: Recombining Order-DAG (~807 tok/s FP8 / ~691 tok/s BF16)
uv run basil-infer --mode dag_order --precision fp8

# Continuous batching (bs=1..64)
uv run basil-infer --batch-size 8 --batched-mode eb_t030 --precision fp8

# Classic diffusion samplers (Ancestral posterior & Rolling Entropy Sampling)
uv run basil-infer --mode ancestral --steps-per-block 32 --temperature 0.0
uv run basil-infer --mode res --gamma 0.15 --min-shift 8

# Custom prompt (think or --no-think)
uv run basil-infer --mode gated_of --precision fp8 --prompt "Solve 3x^2 - 7x + 2 = 0."
```

> **Precision note:** `--precision bf16` works on any modern CUDA GPU (Ampere/Ada/Hopper/Blackwell). `--precision fp8` uses Hopper/Blackwell (`SM90+`) static per-tensor `float8_e4m3fn` (`torch._scaled_mm`) while keeping `lm_head` in `BF16` for zero quantization accuracy drop.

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

# Auto-downloads from HuggingFace Hub (or pass a local folder path)
inf = load_basil_checkpoint("Rhine-AI/basil-1b", device="cuda")

# 1. Fast bs=1 engine (stepwise, lossless, prefix_eb, prefix_eb_t030, gated_of, gated_of_strict, self_of)
engine = SigmaFastBlockEngine(inf, max_seq=4864, buckets=(1, 4, 8, 12), precision="fp8")
text, stats = generate(engine, "Solve 3x^2 - 7x + 2 = 0.", mode="gated_of")
print(f"{stats.tps:.1f} tok/s | TPF={stats.tpf:.2f}\n{text}")

# 2. Fastest lossless mode: Commutative Recombining Order-DAG
dag_engine = TreeSigmaFastBlockEngine(inf, max_seq=4864, buckets=(1, 4, 8, 12), precision="fp8")
text, dstats = generate_dag_tree(dag_engine, "Solve 3x^2 - 7x + 2 = 0.", **DAG_PRESETS["dag_order"])

# 3. Continuous batching (bs=1..64)
batched = ContinuousBatchedBasilEngine(inf, bs=8, max_seq=1536, precision="fp8")
texts, bstats = batched.generate_batch(["What is 17 * 23?"] * 16, mode="eb_t030")

# 4. Ancestral uniform-diffusion posterior & Rolling Entropy Sampling (no CUDA-graph warmup needed)
text_anc, _ = generate_ancestral(inf, "What is 17 * 23?", steps_per_block=32, temperature=0.0)
text_res, _ = generate_res(inf, "What is 17 * 23?", gamma=0.15, min_shift=8)
```

---

## Verified Full-Split Benchmarks (`1× H200`, `bs=1`, `2,483` Questions)

Evaluated on 100% full test splits — **GSM8K (`1,319`)**, **MATH-500 (`500`, `4k` budget)**, **MBPP (`500`)**, **HumanEval (`164`)** — on `1× NVIDIA H200` with warm CUDA graphs:

| `--mode` | `--precision` | GSM8K (`1,319`) | MATH-500 (`500`) | MBPP (`500`) | HumanEval (`164`) | **4-Task Avg** | **Avg tok/s** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stepwise` (`commit_k=1`) | `bf16` | ~73% | ~46% | ~35% | ~45% | ~50.0% | ~330 |
| `lossless` (`ssd_k4_mix`) | `bf16` | `72.6%` | `45.0%` | `35.4%` | `44.5%` | `49.37%` | `652` |
| `lossless` (`ssd_k4_mix`) | `fp8` | `72.3%` | `44.2%` | `34.6%` | `46.3%` | `49.35%` | `761` |
| **`dag_order`** *(Fastest Lossless)* | `bf16` / `fp8` | *(commutative recombination: `+12.4%` BF16 / `+14.4%` FP8 over linear)* | — | — | — | ~50%+ | **`691` / `807`** |
| **`prefix_eb`** *(Peak Acc)* | **`bf16`** | **`73.5%`** | **`46.2%`** | **`37.0%`** | **`47.0%`** | **`50.93%`** | **`903`** |
| **`gated_of`** *(Fast)* | **`fp8`** | **`70.8%`** | **`45.2%`** | **`34.2%`** | **`44.5%`** | **`48.68%`** | **`1,318`** |
| `self_of` *(Max Speed)* | `fp8` | `70.1%` | `41.2%` | `35.0%` | `42.1%` | `47.10%` | **`1,459`** |

### Continuous Batching Throughput (`1× H200`)

| Batch Size | FP8 (`BF16 lm_head`) System / Per-Req | BF16 System / Per-Req |
| :---: | :---: | :---: |
| `bs = 1` | `1,292` / `1,292` tok/s | `1,073` / `1,073` tok/s |
| `bs = 8` | `7,261` / `908` tok/s | `6,457` / `807` tok/s |
| `bs = 32` | `11,880` / `371` tok/s | `10,275` / `321` tok/s |
| `bs = 64` | **`13,460`** / `210` tok/s | **`11,283`** / `176` tok/s |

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
