<p align="center">
  <img src="assets/basil-banner.png" alt="Basil-1B: a reasoning diffusion language model trained from scratch in Basel" width="100%">
</p>

<p align="center">
  <a href="https://basil.rhinelab.ai"><img alt="Blog" src="https://img.shields.io/badge/Blog-basil.rhinelab.ai-2F7D10"></a>
  <a href="https://arxiv.org/abs/2612.37545"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.37545-B31B1B"></a>
  <a href="https://huggingface.co/collections/Rhine-AI/basil"><img alt="Hugging Face Collection" src="https://img.shields.io/badge/%F0%9F%A4%97%20Collection-Rhine--AI%2Fbasil-F1E6C8"></a>
  <a href="https://huggingface.co/Rhine-AI/basil-1b"><img alt="Rhine-AI/basil-1b on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-basil--1b-F1E6C8"></a>
  <a href="https://huggingface.co/Rhine-AI/basil-1b-tsd"><img alt="Rhine-AI/basil-1b-tsd on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-basil--1b--tsd-F1E6C8"></a>
</p>

# Basil-1B

Complete codebase for **Basil-1B** — fast inference (`src/basil_infer`), pretraining and SFT (`src/basil_train`), and post-training / RL / merging / TSD (`src/rl`) — for a 1B-parameter looped uniform-state block-diffusion language model (`block_size=32`, 14 physical DiT layers with 4× recurrent looping over layers 2–6, loophole self-conditioning) trained from scratch in **`~1.9 × 10²¹` FLOPs**.

**Basil-1B** is a one-billion-parameter diffusion language model for mathematics and code, trained from scratch by [Rhine AI Lab](https://rhinelab.ai) at the University of Basel.

- **Trained from scratch** on about 89B tokens in about 1,900 GPU-hours, with no pretrained weights anywhere in its lineage.
- **Looped depth:** a 2-block prelude, a 5-block core reused up to 4 times and a 7-block coda, so each forward pass runs 29 blocks with 1B parameters.
- **Fast:** `1,185 tok/s` on one H200 at `49.71%` average accuracy across GSM8K, MATH-500, MBPP and HumanEval; up to `1,459 tok/s` with Basil-1B-TSD.
- **Level with Gemma-3-1B and LLaDA-8B** on the same four tasks, after training on at least 22× fewer tokens.
- **Post-trained with our own methods:** RL with [GDSD](https://arxiv.org/abs/2605.29398), and [Temporal Self-Distillation (TSD)](https://arxiv.org/abs/2609.15177) for Basil-1B-TSD.
- **Modular install:** default `uv sync` installs only the lightweight inference engine (`PyTorch` + `Triton` + `safetensors` + `tokenizers` + `huggingface-hub`); pretraining/SFT (`uv sync --extra train`) and RL/post-training (`uv sync --extra rl`) are optional extras.

### Three Packages in This Repository

| Package | Install | What It Covers | Docs |
| :--- | :--- | :--- | :--- |
| **[`src/basil_infer/`](src/basil_infer/)** | `uv sync` | Triton + CUDA-Graph inference engine (`bf16` & `fp8`), stepwise / lossless SSD / Prefix-EB / Gated-OF / Self-OF / Order-DAG samplers, continuous batching (`bs=1..64`), and `basil-infer` CLI. | Quickstart below |
| **[`src/basil_train/`](src/basil_train/)** | `uv sync --extra train` | TorchTitan-based pretraining and SFT trainer (FSDP2/HSDP, EMA, DCP checkpoints), `lm-eval-harness` evaluation, and pretraining/SFT data reproduction from `Rhine-AI/basil-1b-data`. | [README](src/basil_train/README.md) · [FINETUNING](src/basil_train/FINETUNING.md) · [DATA](src/basil_train/DATA.md) |
| **[`src/rl/`](src/rl/)** | `uv sync --extra rl` | Standalone 5-stage post-training suite: GSM8K warm-up RL, dual-mode SFT + 0.75× soup, Math/Code/STEM Clipped GDSD RLVR experts, SVD polar merge (`basil-1b`), Temporal Self-Distillation (`basil-1b-tsd`), and HF data builder. | [README](src/rl/README.md) · [DATA](src/rl/DATA.md) |

---

## Results at a Glance

Full test sets of GSM8K, MATH-500, MBPP and HumanEval (`2,483` questions), zero-shot, `1× H200`, `bs=1`, same grading harness for every model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vs-models-speed-accuracy-dark.png">
  <img src="assets/vs-models-speed-accuracy-light.png" alt="Accuracy against decoding speed: Basil-1B is faster than every other diffusion model measured, at the accuracy of Gemma-3-1B and LLaDA-8B" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-vs-training-tokens-dark.png">
  <img src="assets/accuracy-vs-training-tokens-light.png" alt="Accuracy against training tokens: Basil-1B used 89B tokens, at least 22 times fewer than any model compared" width="100%">
</picture>

- **Faster than every other diffusion model measured:** DiffusionGemma-26B (`1,171 tok/s`), LLaDA-2.1-mini (`840`), Uno-0.9B (`519`), FLARE-4B (`404–433`), Uno-7B (`324`), LLaDA-8B and LLaDA-1.5-8B (`148–164`), SDAR-1.7B (`154`) and Dream-7B (`96`).
- **Faster than every autoregressive model run without a separate draft model:** Qwen3-1.7B (`422–505 tok/s`), Llama-3.2-1B (`888`). Llama-3.2-1B with an EAGLE-3 draft model was faster (`1,924 tok/s` at `36.5%`).
- **Accuracy:** level with Gemma-3-1B (`48.2%`), ahead of SmolLM2-1.7B (`36.1%`), Llama-3.2-1B (`34.5%`) and OLMo-2-1B (`32.5%`). Qwen3-1.7B, DeepSeek-R1-1.5B, MobileLLM-R1.5-950M, Uno-0.9B and the 4–26B diffusion models are more accurate, after training on at least 110× more data.

Basil's own operating points, from the two checkpoints:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decoders-speed-accuracy-dark.png">
  <img src="assets/decoders-speed-accuracy-light.png" alt="Speed against accuracy for Basil-1B's decoding modes" width="100%">
</picture>

---

## Hugging Face Collection & Checkpoints

All released models, intermediate checkpoints, and data recipes are grouped in the **[`Rhine-AI/basil` Hugging Face Collection](https://huggingface.co/collections/Rhine-AI/basil)**:

| Artifact | Type | What It Is | When to Use It |
| :--- | :---: | :--- | :--- |
| **[`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b)** | Model | Final post-trained **Basil-1B** built via SVD polar merging of three Clipped-GDSD RL experts (Math, Code, STEM) on top of dual-mode SFT. | **Default checkpoint.** Strongest lossless FP8 accuracy (`49.97% @ 749 tok/s`) and balanced FP8 Gated-OF point (`49.71% @ 1,185 tok/s`). |
| **[`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd)** | Model | **Basil-1B-TSD** trained from `basil-1b` via block-wise Temporal Self-Distillation (distilling commit-time top-$K$ distributions to earlier denoising steps). | **Peak speed / BF16 accuracy.** Reaches `1,318–1,459 tok/s` in FP8 (`gated_of` / `self_of`) and `50.93% @ 903 tok/s` in BF16 (`prefix_eb`). |
| **[`Rhine-AI/basil-1b-checkpoints`](https://huggingface.co/Rhine-AI/basil-1b-checkpoints)** | Models (19 steps) | Intermediate **pretraining** (`step-4860` → `step-41700`, 5.1B–43.7B tokens, decay from `step-33940`) and **SFT** (`step-4880` → `step-39400`, 5.1B–41.3B tokens, decay from `step-34120`) EMA `bf16` checkpoints, plus full `training-state/` at the four stage boundaries (`pretrain/step-33940`, `pretrain/step-41700`, `sft/step-34120`, `sft/step-39400`). | Inspect training trajectories, resume pretraining/SFT exactly, or start custom fine-tuning / RL from an earlier stage. Load any step directly via `org/repo/path/to/folder` (e.g. `Rhine-AI/basil-1b-checkpoints/sft/step-39400`). |
| **[`Rhine-AI/basil-1b-data`](https://huggingface.co/datasets/Rhine-AI/basil-1b-data)** | Dataset | Reproducible pretraining and SFT data-mixture recipe and verification hashes (restricted upstream sources are referenced only and rebuilt with your own HF login). | Rebuilding the pretraining and SFT corpora with `src/basil_train` ([DATA.md](src/basil_train/DATA.md)). |
| **[`Rhine-AI/basil-1b-post-training-traces`](https://huggingface.co/datasets/Rhine-AI/basil-1b-post-training-traces)** | Dataset | Prompt-stripped, verbatim-span-masked (`<<PROMPT:start:end>>`) synthetic & on-policy self-distilled traces for decay and Stage-2 dual-mode SFT (zero upstream prompt text redistributed). | Rebuilding decay and post-training JSONL pools with `src/rl/scripts/prepare_data.py` ([DATA.md](src/rl/DATA.md); pass `--commercial-only` to drop `CC BY-NC` upstream references). |

> **Note on intermediate checkpoints:** Pretraining checkpoints (`pretrain/step-*`) are base models without chat formatting, and `sft/step-39400` is the pre-RL `Basil-Long` SFT checkpoint (before short-solution decay, RL, merging, and TSD). Any step folder loads directly in both `basil-infer --ckpt` and `src/basil_train`'s `init_from`.

---

## Hugging Face `transformers` Quickstart (`trust_remote_code=True`)

Load and run `Rhine-AI/basil-1b` or `Rhine-AI/basil-1b-tsd` directly with standard Hugging Face `AutoModelForCausalLM` / `AutoModel` (no repo clone required):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Rhine-AI/basil-1b"  # or "Rhine-AI/basil-1b-tsd"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
)

inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Solve 3x^2 - 7x + 2 = 0."}],
    tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False))
```

For peak H200 throughput (`1,185–1,459 tok/s` FP8 `bs=1` and up to `13,460 tok/s` continuous batching), install this repository (`uv sync`) and use `basil-infer` below.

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

# TSD: Peak BF16 accuracy (50.93% @ 903 tok/s) & max FP8 speed (1,318 / 1,459 tok/s)
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode prefix_eb --precision bf16
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode gated_of --precision fp8
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode self_of --precision fp8

# Continuous batching (bs=1..64; up to 13,460 tok/s FP8 at bs=64 on 1x H200)
uv run basil-infer --ckpt Rhine-AI/basil-1b --batch-size 8 --batched-mode eb_t030 --precision fp8

# Classic diffusion samplers (Ancestral uniform posterior & Rolling Entropy Sampling)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode ancestral --steps-per-block 32 --temperature 0.0
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode res --gamma 0.15 --min-shift 8

# Intermediate pretraining / SFT checkpoints: a folder of Rhine-AI/basil-1b-checkpoints
uv run basil-infer --ckpt Rhine-AI/basil-1b-checkpoints/sft/step-39400 --mode gated_of --precision bf16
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

src/basil_train/       # optional: the pretraining + SFT code (`uv sync --extra train`)
├── duo/               # DiT, block-diffusion mask, packing, DUO loss, data loaders
├── titan/             # the trainer, built on TorchTitan (FSDP2/HSDP, compile, FP8)
├── evaluation/        # lm-eval-harness wrapper and task definitions
├── configs/           # Basil-1B's pretraining and SFT configs, plus a general fine-tuning config
├── preprocessing/     # tokenize your own data; rebuild our training mixture from its recipe
└── scripts/           # train.sh, tokenize_data.py, reproduce_data.py, export_hf.py, sample.py, eval_*.py

src/rl/                # optional: post-training (RLVR, dual-mode SFT, SVD merge, TSD) (`uv sync --extra rl`)
├── configs/           # stage configs for GSM8K RL, dual-mode SFT, Math/Code/STEM RL, SVD merge, TSD
├── scripts/           # prepare_data.py (rebuilds all RL/SFT/decay pools from Hugging Face)
└── tests/             # unit tests for GDSD, rewards, LoRA/SVD merge, and DUO-ELBO
```

---

## Training, Fine-Tuning, and Post-Training (RL / TSD)

The training and post-training stacks are optional extras so the default inference install (`uv sync`) stays minimal:

### 1. Pretraining & SFT (`src/basil_train`)
```bash
uv sync --extra train
```
- **Fine-tune a released or intermediate checkpoint on your data:** tokenize JSONL/parquet files with `tokenize_data.py`, train with `configs/stages/finetune.toml` (accepts any Hub checkpoint or folder such as `Rhine-AI/basil-1b` or `Rhine-AI/basil-1b-checkpoints/pretrain/step-41700`), export with `export_hf.py`, and decode with `basil-infer`. See [src/basil_train/FINETUNING.md](src/basil_train/FINETUNING.md).
- **Reproduce Basil-1B's pretraining and SFT:** stage configs, training scripts, and exact data reconstruction from [`Rhine-AI/basil-1b-data`](https://huggingface.co/datasets/Rhine-AI/basil-1b-data) are documented in [src/basil_train/README.md](src/basil_train/README.md) and [src/basil_train/DATA.md](src/basil_train/DATA.md).

### 2. Post-Training, RL, Merging & TSD (`src/rl`)
```bash
uv sync --extra rl
```
- **Five post-training stages (`src/rl/configs/`):** Stage 1 GSM8K warm-up RL (`basil-rl-train`), Stage 2 dual-mode SFT + 0.75× soup (`basil-sft`), Stage 3 Math/Code/STEM Clipped GDSD RLVR experts (`basil-rl-train`), Stage 4 SVD polar merge (`basil-merge` → `Basil-1B`), and Stage 5 block-wise temporal self-distillation (`basil-tsd` → `Basil-1B-TSD`). See [src/rl/README.md](src/rl/README.md).
- **Post-training & decay data reproduction:** `src/rl/scripts/prepare_data.py` rebuilds all RL, SFT, TSD, and decay pools directly from public Hugging Face repos plus [`Rhine-AI/basil-1b-post-training-traces`](https://huggingface.co/datasets/Rhine-AI/basil-1b-post-training-traces) (with automatic benchmark decontamination and `--commercial-only` filtering). See [src/rl/DATA.md](src/rl/DATA.md).

---

## Limitations

- Basil-1B knows little outside mathematics and code: on GPQA-Diamond it scores 26–31%, a little above chance (25%).
- It was trained on English only.
- Decoding is not deterministic across batch layouts, because each block's starting noise depends on batch order. Report results over several seeds.
- No safety evaluation has been done.

## Citation

```bibtex
@misc{miele2026basil1bbuildingreasoning,
      title={Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training},
      author={Andrea Miele and Riccardo Tripodi and Robin Faro and Kimon Protopapas and Aurelien Lucchi and Ilija Bogunovic},
      year={2026},
      eprint={2612.37545},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.37545},
}
```

## Acknowledgements

Basil-1B was built at [Rhine AI Lab](https://rhinelab.ai), University of Basel. This work was supported in part by a research gift from [Macroscopic Ventures](https://macroscopic.org).
