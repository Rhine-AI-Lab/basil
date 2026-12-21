# Basil-1B Post-Training & Decay Data Reproduction

`src/rl/src/rl/scripts/prepare_data.py` rebuilds all post-training and decay JSONL datasets strictly from Hugging Face (no local paths) with automatic benchmark decontamination against GSM8K, MATH-500, HumanEval, and MBPP.

## Design: Reference-Only Traces (Zero Upstream Text Redistribution)

All public prompt and solution corpora are fetched directly from their original Hugging Face repositories. Our companion dataset, [`Rhine-AI/basil-1b-post-training-traces`](https://huggingface.co/datasets/Rhine-AI/basil-1b-post-training-traces), stores **only** the synthetic and on-policy self-distilled traces that are not hosted elsewhere — **without duplicating upstream prompt text**:

- **Prompt references:** Every row in `stage2_sigma_traces` (`30,203` rows) and `decay_self_and_qwen_traces` (`63,252` rows) stores `(upstream_repo, upstream_config, upstream_split, upstream_row_idx, prompt_sha256)` instead of the upstream prompt text. `decay_qwen_code_plans` (`842,239` rows) stores `id + plan` only.
- **Verbatim span masking:** Any verbatim substring of the upstream prompt (`>= 40` characters) echoed inside a generated trace (`text_think`, `text_direct`, `reasoning`, `answer`) is replaced with a character-offset placeholder `<<PROMPT:start:end>>` and reconstructed locally from your own Hugging Face download (`100%` bit-exact round-trip verified).
- **Commercial-only filtering:** Two upstream prompt datasets used during development (`KodCode` and `SciQ`) carry `CC BY-NC` licenses. Pass `--commercial-only` to drop all rows referencing `CC BY-NC` upstream datasets.

## Stages

| Stage flag | Output file | Sources |
|---|---|---|
| `stage1` | `stage1_gsm8k_rl.jsonl` | `openai/gsm8k` (`train`) |
| `stage2` | `stage2_dual_mode_sft.jsonl` | `stage2_sigma_traces` (reconstructed from upstream HF repos) + `nvidia/OpenMathInstruct-2` direct math |
| `stage3_math` | `stage3a_math_rl.jsonl` | `openai/gsm8k`, `EleutherAI/hendrycks_math`, `AI-MO/NuminaMath-CoT`, `BytedTsinghua-SIA/DAPO-Math-17k` |
| `stage3_code` | `stage3b_code_rl.jsonl` | `KodCode/KodCode-V1-SFT-R1` (dropped under `--commercial-only`) + `LLM360/guru-RL-92k` |
| `stage3_code_s2` | `stage3b_code_acecode_rl.jsonl` | `TIGER-Lab/AceCode-87K` |
| `stage3_stem` | `stage3c_stem_rl.jsonl` | `cais/mmlu` (`auxiliary_train`), `allenai/ai2_arc` (`ARC-Challenge`), `allenai/sciq` (dropped under `--commercial-only`) |
| `tsd` | `stage5_tsd_prompts.jsonl` | Balanced 1/3 Math + 1/3 Code + 1/3 STEM prompt pool from Stage 3 |
| `decay` | `decay_self_and_qwen_traces.jsonl` + `decay_manifest.json` | `decay_self_and_qwen_traces` (reconstructed from upstream HF repos) + manifest for `decay_qwen_code_plans` and public decay corpora |

## Usage

```bash
# Install with the rl extra
pip install -e ".[rl]"

# Rebuild all post-training + decay datasets
python src/rl/src/rl/scripts/prepare_data.py --stages all --out-dir data/rl

# Strictly commercial-only build (drops KodCode & SciQ CC BY-NC rows)
python src/rl/src/rl/scripts/prepare_data.py --stages all --commercial-only --out-dir data/rl_commercial
```
