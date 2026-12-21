# Fine-tuning Basil-1B on your own data

This guide takes a released checkpoint (`Rhine-AI/basil-1b`, `Rhine-AI/basil-1b-tsd`, or
any checkpoint in the same format), trains it on your data, and exports the result so
`basil-infer` can run it. Every command runs from the repository root.

```text
your data (jsonl / parquet) ──tokenize_data.py──▶ tokenized stage
                                                        │
Rhine-AI/basil-1b ──▶ train.sh + stages/finetune.toml ──┘──▶ trainer checkpoints
                                                                   │
                         basil-infer ◀── export_hf.py ◀────────────┘
```

## 1. Install

```bash
uv sync --extra train
```

## 2. Prepare the data

One JSON object per line (`.jsonl`), or the same columns in `.parquet`. Two row formats:

**Chat / instruction data** (as in Basil-1B's SFT): the model learns to write the reply.

```json
{"prompt": "What is 17 * 23?", "reasoning": "17 * 20 = 340 and 17 * 3 = 51, so 391.", "answer": "17 * 23 = **391**"}
{"prompt": "Name the capital of France.", "answer": "Paris."}
```

`reasoning` is optional. With it, the row trains **think mode** (the reply opens with a
`<think>` block holding the reasoning, then the answer); without it (missing, `null` or
`""`), **no-think mode** (an empty think block, then the answer). Basil-1B was trained on
both, so `basil-infer` can decode in either mode.

**Plain text** (continued pretraining on a domain): every token is learned.

```json
{"text": "Theorem 1. Every bounded monotone sequence of real numbers converges. ..."}
```

Rename your columns to these before tokenizing.

## 3. Tokenize

```bash
uv run --extra train python src/basil_train/scripts/tokenize_data.py data/tokenized \
    --stage finetune --seq-len 8192 \
    --source mydata='data/train-*.jsonl'
```

- `--source NAME=FILES` adds one dataset (a file, a glob, or comma-separated files);
  repeat it to mix several. The format is detected from the columns; force it with
  `NAME=sft:FILES` or `NAME=pretrain:FILES`.
- `--seq-len` must equal the `training.seq_len` you train with. A document that does not
  fit one row is dropped and counted (chat documents keep 32 tokens of room for the
  prompt alignment).
- 1% of each dataset (at most 1,000 documents) is held out for validation
  (`--valid-fraction`, `--valid-max`).
- The tokenizer is Basil-1B's, downloaded from `Rhine-AI/basil-1b`; pass `--tokenizer`
  only for a checkpoint with a different one.

It prints how many documents and tokens each dataset kept, and the line to put in the
config:

```text
data.tokenized_stage = "/abs/path/data/tokenized/stages/finetune"
```

## 4. Configure

Copy `src/basil_train/configs/stages/finetune.toml` (or edit it in place) and set:

| Setting | What to put |
| :--- | :--- |
| `[stage] init_from` | `"Rhine-AI/basil-1b"` (default), `"Rhine-AI/basil-1b-tsd"`, `"<repo>@<revision>"` for a branch or tag, a local folder with `model.safetensors`, or a trainer checkpoint such as `"${CKPT_ROOT}/sft/step-last"` |
| `[stage] init_weights` | `"raw"` for a released checkpoint; `"ema"` or `"raw"` for a trainer checkpoint |
| `[model] tokenizer_path` | leave `""` to use the released checkpoint's `tokenizer/`; set it when `init_from` is a trainer checkpoint |
| `[data] tokenized_stage` | the path `tokenize_data.py` printed |
| `[data] align_prompt_to_block` | `true` for chat data (the reply starts on its own diffusion block, as in SFT), `false` for plain text |
| `[data] reasoning_drop_prob` | chat data only: the fraction of rows with reasoning also trained without it (Basil-1B's SFT: `0.1`). `0.0` keeps the rows as they are |
| `[optimizer] lr` | the peak learning rate. Basil-1B's SFT used `1.2e-4` over 40B tokens; for a small dataset start around `3e-5` and compare a few values |
| `[training] steps` | see below |
| `[training] seq_len` | as in step 3: `8192`, or `16384` with `local_batch_size = 1` for long documents |
| `[checkpoint] folder` | where checkpoints go (default `${CKPT_ROOT}/finetune`) |

**Steps.** One step is `tokens_per_step` = 262,144 tokens (32 rows of 8,192). Packing
leaves some of every row as padding, so for one epoch

```text
steps ≈ training tokens (printed by tokenize_data.py) / (262,144 × 0.95)
```

and multiply by the number of epochs. To see exactly how your data packs:

```bash
uv run --extra train python src/basil_train/scripts/check_packing.py \
    --job.config_file src/basil_train/configs/duodit_1b_w2048.toml \
    --job.config_file src/basil_train/configs/stages/finetune.toml
```

The LR warms up for 20 steps, stays constant, and decays linearly to zero over the last
20% of the steps (`[lr_scheduler]`). EMA is off: on a short run it lags the weights.

## 5. Train

```bash
export CKPT_ROOT=/path/to/checkpoints
STAGE_CONFIG=src/basil_train/configs/stages/finetune.toml \
GPUS=0,1,2,3 RUN_NAME=my_finetune src/basil_train/scripts/train.sh
```

- Add `--summary` first to print the resolved config and where it starts from, without training.
- `GPUS` takes any number of GPUs on one node; gradient accumulation adjusts so the step
  size stays `tokens_per_step`. If a GPU runs out of memory, lower `local_batch_size`.
- The model is sharded over all GPUs (FSDP) by default; `[parallelism]` changes the
  layout, e.g. `data_parallel_replicate_degree = 2`, `data_parallel_shard_degree = 4`
  for 2 copies of 4 shards each on 8 GPUs (see the training README's GPU layout).
- Overrides without editing the file: `EXTRA_ARGS="--optimizer.lr 1e-5 --training.steps 500"`.
- Logs go to `logs/my_finetune/train.txt` and TensorBoard to `outputs/my_finetune/tb/`;
  set `[metrics] enable_wandb = true` (with `WANDB_API_KEY`) for Weights & Biases.
- Validation loss on the held-out split is logged every `validation.freq` steps, per
  dataset with `per_source = true`.
- A killed run restarts from its last checkpoint with the same command.

## 6. Export and run

```bash
uv run --extra train python src/basil_train/scripts/export_hf.py exported/my_finetune \
    --run outputs/my_finetune --weights raw --max-seq-len 16384

uv run basil-infer --ckpt exported/my_finetune --mode gated_of --precision bf16
```

- `--weights raw` because EMA was off; use `ema` for runs that kept one.
- `--max-seq-len 16384` keeps the context Basil-1B was fine-tuned for; without it the
  export uses the run's `seq_len`.
- `--step` picks a checkpoint other than the last.

The folder holds `config.json`, `model.safetensors` (bf16) and `tokenizer/`, the same
files as `Rhine-AI/basil-1b`: load it with `load_basil_checkpoint("exported/my_finetune")`,
or upload it to the Hugging Face Hub as is.

## Starting from other checkpoints

`init_from` accepts any checkpoint in the release format, so the same config fine-tunes
`Rhine-AI/basil-1b-tsd`, one of your own exports, or a specific revision of a repo
(`"Rhine-AI/<repo>@<revision>"`). A trainer checkpoint folder works too (with
`init_weights = "ema"` to start from its EMA shadow, and `tokenizer_path` set).
