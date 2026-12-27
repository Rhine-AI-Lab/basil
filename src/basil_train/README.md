# basil_train: training code for Basil-1B

The code that pretrained and fine-tuned Basil-1B: a DiT under the uniform-state
**DUO** block-diffusion objective on packed rows, with looped depth (a 5-block core
reused up to 4 times), loopholing (self-conditioning on the previous pass's latent)
and Muon + AdamW, on a trainer built on TorchTitan (FSDP2 / HSDP / DDP, `torch.compile`,
optional FP8).

It covers **pretraining and SFT** (see the [technical report](https://arxiv.org/abs/2612.37545)). The later stages behind the released checkpoints
(distillation, GDSD RL, TSVM merging, TSD) are in [`src/rl/`](../rl/), so this package alone
reproduces Basil-1B up to its SFT checkpoint, not `Rhine-AI/basil-1b` itself.

To fine-tune a released checkpoint on your own data, see **[FINETUNING.md](FINETUNING.md)**.

## Install

The training dependencies are an optional extra; `basil-infer` alone never needs them.

```bash
uv sync --extra train                  # + torchdata, datasets, wandb, tensorboard, ...
uv sync --extra train --extra fp8      # + torchao, for FP8 training (--model.converters quantize.linear.float8)
uv sync --extra train --group eval     # + lm-eval, for scripts/eval_*.py
```

On a cluster with a system PyTorch (an NGC container, say), make a venv that sees it
instead: `uv venv --system-site-packages`, then `uv sync --extra train --no-install-package torch`.

## Layout

```text
src/basil_train/
├── duo/           model-agnostic parts: DiT backbone, block-diffusion mask, packing,
│   │              DUO loss, noise schedule, decoders, ELBO scoring, checkpoint loading
│   └── data/      chat-template formatting, the pre-tokenized stage loader, a parquet loader
├── titan/         the trainer: train loop, config, checkpointing, distributed, models/duodit
├── evaluation/    lm-eval-harness wrapper and our task definitions (tasks/)
├── configs/       duodit_1b_w2048.toml (the model + shared run settings), debug.toml,
│                  stages/ (pretrain, sft, finetune), eval/
├── preprocessing/ tokenizing your own data (tokenize.py) and rebuilding our mixture (reproduce.py)
└── scripts/       train.sh, tokenize_data.py, reproduce_data.py, export_hf.py, sample.py, eval_*.py,
                   check_packing.py, check_resume.py
```

Run every command from the repository root; runs write `outputs/<run>/` and `logs/<run>/` there.

## Running a stage

A run is the model config `configs/duodit_1b_w2048.toml` (the architecture and the
settings every stage shares) layered with a **stage config** (where it starts from, the
LR schedule, steps and data). Later config files override earlier ones key by key;
lists such as `[[validation.extra]]` are replaced whole.

```bash
export TOKENIZER_PATH=/path/to/tokenizer          # a folder holding tokenizer.json
export TOKENIZED_ROOT=/path/to/tokenized/mixture  # holds stages/ and documents/
export CKPT_ROOT=/path/to/checkpoints

STAGE_CONFIG=src/basil_train/configs/stages/pretrain.toml \
GPUS=0,1,2,3,4,5,6,7 RUN_NAME=pretrain src/basil_train/scripts/train.sh
```

`scripts/train.sh --summary` prints the resolved config, where the stage starts from and
the latest checkpoint, without launching. CLI overrides go in `EXTRA_ARGS`
(`EXTRA_ARGS="--training.steps 100"`); `basil-train --help` lists every option.

**Stage handoff.** A stage with `[stage].init_from` starts from that checkpoint's
**weights only**, the raw ones or the EMA shadow (`init_weights`); optimizer, LR schedule,
data position, step counter and EMA start fresh. `init_from` takes a trainer step folder
(`.../step-1000`, or `.../step-last` for the latest), a folder holding `model.safetensors`,
or a Hugging Face repo id (`Rhine-AI/basil-1b`, optionally `@revision`) or a folder of one
(`Rhine-AI/basil-1b-checkpoints/pretrain/step-41700`: our intermediate checkpoints, see that repo's card). Once the stage has
written its own checkpoint, a restart resumes that instead, with the full state.

**Resume** is exact: a run killed and resumed matches the uninterrupted run bit for bit
(`scripts/check_resume.py`). Noise and loop counts are reseeded per step, the data loader
checkpoints its position, and checkpoints are written every `checkpoint.interval_tokens`
real tokens (5B by default). The data position is a place in the stage's order, so a
resume continues correctly only on the same stage data and data settings (`seq_len`,
`pack_lookahead`, `align_prompt_to_block`, the reasoning drop) as the run that wrote it,
and with the same number of data-parallel ranks and loader workers; the loader checks only
the last. To resume one of our checkpoints mid-stage, rebuild the stage with
[DATA.md](DATA.md), which verifies it byte for byte, and keep the stage config's data
settings; to train on other data, start from the weights with `init_from`. This holds for
pretraining. The SFT stage rebuilds with violetto's answers regenerated, which changes
document lengths and removes some entries, so an SFT state does not resume on the same
data stream (the loader does not notice); use it with `init_from` or as a reference.

**Weights.** The trainer keeps fp32 master weights and optimizer state, and computes in
bf16 (`training.mixed_precision_param`); gradients are reduced in fp32.

**GPU layout.** `[parallelism]` sets how the model is spread over the GPUs; the
product of the two degrees must equal the number of GPUs.

| Layout | `data_parallel_replicate_degree` | `data_parallel_shard_degree` |
| :--- | ---: | ---: |
| FSDP over all GPUs (`finetune.toml`) | 1 | -1 (all) |
| HSDP, 2 copies x 4 shards (Basil-1B, 8 GPUs) | 2 | 4 |
| DDP, a full copy per GPU | N | 1 |

Override it at launch, e.g.
`EXTRA_ARGS="--parallelism.data_parallel_replicate_degree 1 --parallelism.data_parallel_shard_degree -1"`.
The step size stays `tokens_per_step` whatever the layout (accumulation adapts), so
the recipe is unchanged, though not bit-identical to our runs. On GPUs with less memory
than an H200, also set `fsdp_reshard_after_forward = "default"`. `train.sh` launches
on one node; for several, run `torchrun` yourself.

## Reproducing Basil-1B (up to SFT)

| Stage | Config | Starts from | Data | Steps | Rows |
| :--- | :--- | :--- | :--- | ---: | :--- |
| Pretraining | `stages/pretrain.toml` | scratch | `${TOKENIZED_ROOT}/stages/pretrain` (43.0B tokens, one pass) | 41,700 | 8,192 tokens, 1M tokens/step |
| SFT | `stages/sft.toml` | the pretraining EMA weights | `${TOKENIZED_ROOT}/stages/sft` (40.4B tokens, one pass) | 39,400 | 16,384 tokens, 1M tokens/step |

Pretraining and SFT each use warmup, a constant LR, then a linear decay to zero over the
last 18.6% (pretraining) and 13.4% (SFT) of their steps. Both ran on one node of 8 H200s
(HSDP, 2 replicas × 4 shards). The configs read the tokenized data from `${TOKENIZED_ROOT}`;
[DATA.md](DATA.md) explains how to rebuild it from the upstream datasets
(`scripts/reproduce_data.py`): byte for byte, except one synthetic SFT source whose answers
you regenerate (`scripts/regenerate_violetto.sh`).

## Your own data

`scripts/tokenize_data.py` turns jsonl / parquet files (`text`, or
`prompt` / `reasoning` / `answer`) into a stage, formatted exactly as Basil-1B's data was.
See [FINETUNING.md](FINETUNING.md).

## Sampling, export and evaluation

```bash
# Decode from a trainer checkpoint (EMA weights, 4 loops, the confidence decoder)
uv run --extra train python src/basil_train/scripts/sample.py outputs/<run> "What is 2 + 3?"

# Export to the release format, then decode with the fast engine
uv run --extra train python src/basil_train/scripts/export_hf.py exported/ --run outputs/<run>
uv run basil-infer --ckpt exported/ --mode gated_of --precision bf16

# lm-eval tasks, sharded over the idle GPUs (needs --group eval)
uv run --extra train --group eval python src/basil_train/scripts/eval_launch.py \
    src/basil_train/configs/eval/final.toml [--dry-run]
```

## Credits and license

The trainer in `titan/` is based on [TorchTitan](https://github.com/pytorch/torchtitan)
(Meta, BSD 3-Clause); those files keep Meta's header and [NOTICE](NOTICE) holds the license
text. Loopholing follows LDDM (arXiv:2510.19304), the block-diffusion attention follows
Block Diffusion (arXiv:2503.09573), the entropy-bounded decoder (`decoder = "entropy"`) is
DiffusionGemma's resampler (its Algorithm 1, with the defaults of its Table 2), and Muon is Keller
Jordan's (2024).
