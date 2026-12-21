# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Based on TorchTitan's job_config.py, with the sections the DuoDiT path reads.
# The defaults are Basil-1B's settings (looped depth, loopholing, Muon + AdamW,
# EMA, 8k context, 1M tokens per step), so a minimal TOML trains that model.

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import torch

from basil_train.titan.tools.logging import logger


@dataclass
class Job:
    config_file: list[str] = field(default_factory=list)
    """TOML files the run was built from, in merge order (flavor, then stage).
    Pass `--job.config_file` once per file; later files override earlier ones."""

    dump_folder: str = "./outputs"
    """Folder to dump job outputs"""

    description: str = "default job"
    """Description of the job"""

    print_config: bool = False
    """Print the job configs to terminal"""

    save_config_file: str | None = "config.json"
    """Path, relative to dump_folder, to save the resolved job config into.
    The samplers read the `[diffusion]`, `[loop]` and `[data]` settings back
    from it, so it is on by default."""


@dataclass
class Profiling:
    enable_profiling: bool = False
    """Whether to enable pytorch profile"""

    save_traces_folder: str = "profile_traces"
    """Trace files location"""

    profile_freq: int = 10
    """How often to collect profile traces, in iterations"""

    profiler_active: int = 1
    """The steps profiler is active for (torch.profile.schedule)."""

    profiler_warmup: int = 3
    """Warmup steps before the active step in each profiling cycle."""

    enable_memory_snapshot: bool = False
    """Whether to dump memory snapshot"""

    save_memory_snapshot_folder: str = "memory_snapshot"
    """Memory snapshot files location"""


@dataclass
class Metrics:
    log_freq: int = 20
    """How often to log metrics, in iterations"""

    enable_tensorboard: bool = False
    """Whether to log metrics to TensorBoard"""

    disable_color_printing: bool = False
    """Whether to disable color printing in logs"""

    save_tb_folder: str = "tb"
    """Folder to dump TensorBoard states"""

    save_for_all_ranks: bool = False
    """Whether to save TensorBoard/Wandb metrics for every rank or rank 0 only."""

    enable_wandb: bool = True
    """Whether to log metrics to Weights & Biases"""

    wandb_project: str = "basil"
    """WandB project name"""

    wandb_entity: str | None = None
    """WandB entity (team or username)"""

    wandb_base_url: str | None = None
    """WandB server URL for an optional self-hosted instance"""

    wandb_mode: str = "online"
    """WandB mode: online, offline, or disabled"""

    wandb_name: str | None = None
    """WandB run name. If None, the dump folder's basename."""

    wandb_resume: bool = True
    """On checkpoint resume, continue the W&B run whose id the checkpoint
    stores. False starts a new run instead (e.g. a branch off an earlier
    checkpoint, whose steps the old run has already logged past)."""


@dataclass
class Model:
    flavor: str = "1b_w2048"
    """Which DuoDiT flavor to train (see `titan.models.duodit.duodit_args`).
    The flavor fixes the architecture: dim, n_layers, n_heads, cond_dim,
    mlp_ratio, and the default `loop.layers`."""

    tokenizer_path: str = "${TOKENIZER_PATH}"
    """Tokenizer folder (holding tokenizer.json) or the tokenizer.json itself.
    Empty: the `tokenizer/` folder of `[stage].init_from`, which a released
    checkpoint has."""

    converters: list[str] = field(default_factory=list)
    """Model converters to apply, e.g. `quantize.linear.float8` for FP8
    training (needs the `fp8` extra, torchao)."""

    print_after_conversion: bool = False
    """Print the model definition after all converters have been applied."""

    rotary_base: int = 500_000
    """RoPE base, fixed for every stage (decided 2026-10-16): the final SFT
    stage reaches 16k positions, so the base is chosen for that from
    pretraining on rather than raised later -- the rotary table is a buffer
    every checkpoint carries. 500,000 is Llama 3's value; the model's own
    default is 10,000."""


@dataclass
class TokenizerSpecial:
    """Strings of the chat-template tokens. Each must be ONE id in the tokenizer;
    the loader checks this at startup."""

    im_start: str = "<|im_start|>"
    im_end: str = "<|im_end|>"
    think: str = "<think>"
    think_end: str = "</think>"
    eos: str = "<|endoftext|>"
    pad: str = "<|pad|>"


@dataclass
class Tokenizer:
    special: TokenizerSpecial = field(default_factory=TokenizerSpecial)


@dataclass
class Diffusion:
    """The objective and the attention-mask structure."""

    block_size: int = 32
    """Diffusion block width; documents start on this grid."""

    noise_schedule: Literal["log-linear"] = "log-linear"
    noise_eps: float = 1e-3
    sampling_eps: float = 1e-3

    antithetic_sampling: bool = True
    """Stratified per-block t. Stratification is within the microbatch: under
    packing the scored block count varies every step, so a fixed global grid
    would slice the wrong region."""

    sampling_use_float64: bool = True
    """Promote the predicted x0 distribution to float64 for the samplers'
    posterior arithmetic, matching original Duo's sampling.use_float64=true."""

    loss_reduction: Literal["document", "token"] = "token"
    """Flat mean over scored tokens, or a mean of per-document means."""

    causal_x0: bool = False
    """Clean stream token-causal instead of block-causal."""

    causal_xt: bool = False
    """Noised stream causal within a block instead of bidirectional."""

    use_flex_attention: bool = True
    """FlexAttention BlockMask (rebuilt per step from doc_ids) instead of a
    dense SDPA mask."""

    flex_attention_block_size: int = 128
    compile_flex_mask: bool = True

    loophole: bool = True
    """Loopholing (LDDM, Jo et al., arXiv:2510.19304): the noisy stream's input
    embeddings also receive `LayerNorm(latent)`, the latent being a previous
    pass's last hidden state before the final norm; the norm starts at zero.
    Trained by self-conditioning, which costs one no-grad backbone forward per
    microbatch. Adds parameters, so a checkpoint does not cross this flag."""

    loophole_self_cond_rate: float = 0.9
    """Probability that a row's graded pass reads the first pass's latent
    rather than zeros. Drawn per row, so every rank runs the first pass and
    FSDP's collectives stay in lockstep. Validation always reads it."""


@dataclass
class Loop:
    """Looped depth: a run of blocks revisited S times."""

    layers: list[int] | None = None
    """Contiguous physical blocks revisited S times. None (unset) uses the
    flavor's own default; an empty list disables looping, and with it the
    input write, the noise state and iteration conditioning."""

    train_max_loops: int = 4
    """S ~ U{1..train_max_loops} during training."""

    inference_loops: int = 4
    """S at evaluation and decoding."""

    input_injection: Literal["none", "embed", "prelude"] = "prelude"
    """Write the loop's input back into the stream at every visit: 'embed' the
    token embeddings, 'prelude' the state the head blocks produced, 'none' no
    write. Adds a gated `DiagonalWrite`, so it changes the state dict."""

    state_init: Literal["input", "noise"] = "noise"
    """Where the recurrent state starts. 'noise' is a fresh
    N(0, I/d) every forward, the input reaching the core only through the
    write. Adds no parameters -- so no checkpoint records it, and evaluation
    restates it from the run's config."""

    iter_conditioning: bool = False
    """Condition each visit on its loop index (adds a timestep embedder). With
    state_init='input' this is the 'recurrent' mode."""


@dataclass
class Optimizer:
    name: Literal["Muon", "AdamW"] = "Muon"
    """`Muon` orthogonalizes the 2-D matrices and runs AdamW on the rest in one
    optimizer object; `AdamW` is plain AdamW everywhere."""

    lr: float = 1e-3
    """Learning rate"""

    beta1: float = 0.9
    beta2: float = 0.95
    """AdamW moment decays"""

    eps: float = 1e-8
    """AdamW epsilon"""

    weight_decay: float = 0.1
    """Decoupled weight decay (`p *= 1 - lr * wd`)."""

    weight_decay_1d: bool = False
    """Also decay 1-D parameters (norms, biases, gates) and the embedding and
    output tables. Off: only the 2-D matrices are decayed."""

    momentum: float = 0.95
    """Muon momentum (Nesterov by default)."""

    muon_lr: float | None = None
    """Learning rate of the Muon half. None uses `lr`, which is right under
    `muon_adjust_lr = "match_rms_adamw"`."""

    muon_adjust_lr: Literal["match_rms_adamw", "original"] = "match_rms_adamw"
    """"match_rms_adamw" scales each orthogonalized update by
    0.2 * sqrt(max(rows, cols)) to AdamW's update RMS (Liu et al. 2025), so
    AdamW's lr and weight decay carry over unchanged. "original" is Keller
    Jordan's max(1, rows / cols) ** 0.5, which wants its own ~0.02 muon_lr."""

    muon_ns_steps: int = 5
    """Newton-Schulz iterations per orthogonalization."""

    muon_nesterov: bool = True
    """Nesterov momentum, as in the reference Muon."""

    muon_split_qkv: bool = True
    """Orthogonalize each fused `attn_qkv.weight` as its separate Q, K and V
    row blocks (three (dim, dim) matrices) instead of one (3*dim, dim) matrix."""

    implementation: Literal["for-loop", "foreach", "fused"] = "fused"
    """AdamW implementation ('fused' is CUDA only)."""


@dataclass
class LRScheduler:
    warmup_steps: int = 2000
    """Linear warmup steps."""

    decay_ratio: float | None = 0.0
    """Fraction of `training.steps` spent decaying, at the end of the stage
    (warmup-stable-decay). 0 keeps the LR constant after warmup; None decays
    from the end of warmup."""

    decay_type: Literal["linear", "sqrt", "cosine"] = "linear"
    """Decay curve."""

    min_lr_factor: float = 0.0
    """Floor of the decay, as a fraction of `optimizer.lr`."""


@dataclass
class DataLoader:
    """Settings passed to StatefulDataLoader."""

    num_workers: int = 4
    """Worker processes per rank."""

    persistent_workers: bool = True
    """Keep workers alive between epochs. Only valid when num_workers > 0."""

    pin_memory: bool = True
    """Copy tensors to CUDA pinned memory before returning them."""

    prefetch_factor: int | None = 2
    """Batches loaded in advance by each worker (num_workers > 0)."""


@dataclass
class DataSource:
    """One `[[data.sources]]` entry."""

    name: str = ""
    """Short name, used in logs (`data/<name>/*`) and in the fingerprint."""

    path: str = ""
    """Glob of `.parquet` files."""

    weight: float = 1.0
    """Unnormalized sampling weight."""

    kind: Literal["pretrain", "sft"] = "pretrain"
    """`pretrain` reads `text`; `sft` reads `prompt`, `reasoning`, `answer`."""

    columns: dict[str, str] = field(default_factory=dict)
    """Column renames, canonical -> actual, e.g. `{ text = "content" }`."""

    val_path: str = ""
    """Optional glob of explicit validation files. Empty takes the contiguous
    last `data.val_ratio` of this source's rows."""

    drop_overlength: bool | None = None
    """Override `data.drop_overlength` for this source."""


@dataclass
class Data:
    sources: list[DataSource] = field(default_factory=list)
    """The mixture. Rows are drawn per document in proportion to `weight`."""

    pack_lookahead: int = 16
    """Documents the packer holds to choose from when filling a row."""

    val_ratio: float = 0.01
    """Contiguous tail fraction of each source held out for validation."""

    drop_overlength: bool = True
    """A document longer than a whole row: drop it (true) or truncate it to
    `seq_len` (false). Counted under `data/<source>/skipped_rows` either way."""

    align_prompt_to_block: bool = False
    """Left-pad every SFT context to a multiple of block_size, so the target
    (`<think>` in think mode, the answer in no-think mode) opens a block of its
    own. On for the final SFT stage only. The samplers
    read it back from the run's config."""

    reasoning_drop_prob: float = 0.0
    """Fraction of SFT rows WITH reasoning trained in no-think mode instead:
    their reasoning is dropped and the empty think block
    `<think>\\n\\n</think>\\n\\n` becomes context, so only the answer is
    scored (`duo.data.formatting.sft_layout`). Deterministic per document and
    pass; never applied to validation. Rows with empty reasoning are always in
    no-think mode. 0 (default): only those."""

    reasoning_drop_by_source: dict[str, float] = field(default_factory=dict)
    """Per-source override of `reasoning_drop_prob`, by source name (the
    stage plan's names for a tokenized stage, `[[data.sources]]` names
    otherwise). Use 0 for sources whose answer is only a final result."""

    tokenized_stage: str = ""
    """A pre-tokenized stage folder (`<mixture>/stages/<stage>`, see
    `duo.data.tokenized`). When set, the stage's plan fixes the documents and
    their order, and `sources` must be empty."""

    streaming: bool = False
    """THROUGHPUT CHECKS ONLY. Read parquet row groups in file order with
    pyarrow instead of through the HF Arrow cache: no conversion and nothing
    written to disk, but no shuffle, no validation split and no exact resume,
    so it refuses to run with checkpointing or validation enabled."""


@dataclass
class Training:
    local_batch_size: int = 16
    """Maximum per-device microbatch."""

    global_batch_size: int = -1
    """Global batch in rows (defaults to local_batch_size * data-parallel
    degree). Ignored when tokens_per_step is set."""

    tokens_per_step: int | None = 1_048_576
    """Target padded tokens per optimizer step; gradient accumulation is
    derived from it and local_batch_size. Takes precedence over
    global_batch_size."""

    seq_len: int = 8192
    """Packed row length."""

    max_norm: float | int = 1.0
    """Max norm for gradient clipping"""

    steps: int = 10_000
    """Optimizer steps in this stage."""

    enable_cpu_offload: bool = False
    """CPU-offload parameters, gradients and optimizer states under FSDP."""

    mixed_precision_param: Literal["bfloat16", "float32"] = "bfloat16"
    """Parameter dtype under FSDP mixed precision, or autocast dtype under DDP
    and single-device training."""

    mixed_precision_reduce: Literal["float32"] = "float32"
    """Reduction dtype under FSDP."""

    float32_matmul_precision: Literal["highest", "high", "medium"] = "highest"
    """`torch.set_float32_matmul_precision`, applied at trainer start-up."""

    gc_freq: int = 50
    """Python garbage collection interval, in steps"""

    gc_debug: bool = False
    """gc.collect() every step to find reference cycles holding CUDA tensors."""

    dataloader: DataLoader = field(default_factory=DataLoader)
    """DataLoader configuration"""


@dataclass
class Parallelism:
    """FSDP2 or DDP only: there is no TP/PP/CP plan for this model."""

    data_parallel_replicate_degree: int = 1
    """Replicas. >1 with shard degree 1 is DDP; with shard degree >1, HSDP."""

    data_parallel_shard_degree: int = -1
    """FSDP shard degree. -1 takes the remaining ranks."""

    fsdp_reshard_after_forward: Literal["default", "always", "never"] = "default"
    """`reshard_after_forward` policy for fully_shard."""

    ddp_bucket_cap_mb: int = 100
    """DDP gradient bucket size; ignored by FSDP/HSDP."""

    ddp_gradient_as_bucket_view: bool = False
    """Store DDP gradients as views into all-reduce buckets to avoid copies."""


@dataclass
class Stage:
    """Where this stage starts from. Every stage after the first loads the
    previous stage's WEIGHTS only; optimizer, scheduler, data and step start
    fresh. A crash-resume within the stage restores everything instead."""

    name: str = ""
    """Stage label (pretrain, sft, finetune, ...), logged only."""

    init_from: str = ""
    """Where the weights come from: a trainer step folder (`.../step-1000`), a
    checkpoint folder plus `last` (`.../step-last`), a released checkpoint
    folder holding `model.safetensors`, or a Hugging Face repo id
    (`Rhine-AI/basil-1b`, optionally `@revision`). Empty for the first stage."""

    init_weights: Literal["", "raw", "ema"] = ""
    """Which weights `init_from` provides: the raw model or its EMA shadow.
    Required whenever init_from is set; there is no default. A released
    safetensors checkpoint holds one set of weights, so use `raw` for it."""

    allow_new_params: bool = True
    """Leave parameters missing from the checkpoint at their initialization
    (turning loophole or loop arms on at a stage boundary)."""


@dataclass
class Checkpoint:
    enable: bool = True
    """Whether to checkpoint."""

    folder: str = "checkpoint"
    """Checkpoint folder, relative to `job.dump_folder` unless absolute."""

    interval: int = 500
    """Checkpointing interval in steps. Ignored when `interval_tokens` is set."""

    interval_tokens: int = 5_000_000_000
    """Checkpoint when the global count of REAL tokens (padding excluded)
    crosses a multiple of this; 0 uses `interval`. The folder is marked with
    `.token_milestone` and never purged. The count is reduced across ranks on
    metrics steps only, so a boundary is acted on at the next log step."""

    save_best_validation: bool = False
    """Also keep (and mark) the best-validation checkpoint."""

    initial_load_path: str | None = None
    """Checkpoint step folder, or released checkpoint folder holding
    `model.safetensors`, to warm-start from when `folder` is empty. Set by
    `[stage].init_from`; rarely set by hand."""

    initial_load_weights: Literal["raw", "ema"] = "raw"
    """Which weights of `initial_load_path` to load: the live parameters or the
    EMA shadow. Set by `[stage].init_weights`."""

    initial_load_allow_partial: bool = True
    """Load `initial_load_path` with `allow_partial_load`, so parameters new to
    this model stay at their initialization. Set by `[stage].allow_new_params`."""

    last_save_model_only: bool = False
    """Save only the model at the last step. Off, so the next stage can choose
    raw or EMA weights from the final checkpoint."""

    export_dtype: Literal["float16", "bfloat16", "float32"] = "float32"
    """Dtype of a model-only last save."""

    async_mode: Literal["disabled", "async", "async_with_pinned_mem"] = "async"
    """Asynchronous checkpoint saving mode."""

    keep_latest_k: int = 0
    """Keep only the latest k checkpoints (0 keeps all; k cannot be 1).
    Token-milestone and best-validation folders are never purged."""

    load_step: int = -1
    """Load this step on resume; -1 loads the latest."""

    exclude_from_loading: list[str] = field(default_factory=list)
    """State keys to skip on resume, e.g. `optimizer,lr_scheduler`."""

    enable_first_step_checkpoint: bool = False
    """Save right after step 1, to test checkpointing on a new system."""

    load_only: bool = False
    """Load checkpoints but never save."""


@dataclass
class ActivationCheckpoint:
    mode: Literal["selective", "full", "memory_budget", "none"] = "none"
    """Activation checkpointing mode."""

    selective_ac_option: str = "2"
    """'int' (e.g. 2) checkpoints every nth block, 'op' is op-level SAC."""

    per_op_sac_force_recompute_mm_shapes_by_fqns: list[str] = field(
        default_factory=list
    )
    """Under op-level SAC, force-recompute mm shapes matching these modules."""

    early_stop: bool = False
    """Stop recomputing early once every activation is rematerialized."""

    memory_budget: float = 0.5
    """mode = "memory_budget": compute/memory trade-off for the partitioner."""

    visualize_memory_budget_pareto: bool = False
    """Dump the memory-budget pareto SVG to the dump folder."""

    preserve_rng_state: bool = False
    """Stash and restore RNG state around checkpointed regions."""

    determinism_check: str = "default"
    """torch.utils.checkpoint determinism function."""

    debug: bool = False
    """Capture AC debug information."""


@dataclass
class Compile:
    enable: bool = True
    """Compile the backbone with torch.compile(dynamic=False)."""

    components: list[str] = field(default_factory=lambda: ["model"])
    """Which components to compile."""

    backend: str = "inductor"


@dataclass
class Float8Linear:
    """Read only when `quantize.linear.float8` is in `model.converters`."""

    enable_fsdp_float8_all_gather: bool = True
    """Float8 all-gather in FSDP (tensorwise scaling; inert without FSDP)."""

    precompute_float8_dynamic_scale_for_fsdp: bool = True
    """Precompute float8 scales for FSDP (tensorwise scaling; inert without FSDP)."""

    recipe_name: Literal["tensorwise", "rowwise", "rowwise_with_gw_hp"] | None = None
    """Float8 recipe name; None is tensorwise."""

    filter_fqns: list[str] = field(default_factory=lambda: [
        "output", "adaLN_modulation", "sigma_map", "loop_map", "auto_filter_small_kn",
    ])
    """Modules kept in bf16. `output` because the fused DUO loss reads
    `output.weight` and does its own matmul, so a converted head would be
    bypassed. `adaLN_modulation`, `sigma_map` and `loop_map` for correctness:
    they run on the compact conditioning (1 + n_blocks rows per sample, or S
    rows), and FP8's backward needs a converted linear's row count to be a
    multiple of 16. `auto_filter_small_kn` then skips what is too small to gain."""

    emulate: bool = False
    """Emulate float8 GEMMs (tests only; incompatible with torch.compile)."""


@dataclass
class QuantizedLinear:
    float8: Float8Linear = field(default_factory=Float8Linear)


@dataclass
class Quantize:
    linear: QuantizedLinear = field(default_factory=QuantizedLinear)


@dataclass
class Comm:
    init_timeout_seconds: int = 300
    """Timeout for collectives during initialization and the first step."""

    train_timeout_seconds: int = 100
    """Timeout for collectives after the first step."""

    trace_buf_size: int = 20000
    """Flight recorder ring buffer size; 0 disables it."""

    save_traces_folder: str = "comm_traces"
    """Flight recorder trace files location"""

    save_traces_file_prefix: str = "rank_"
    """Flight recorder trace files prefix"""


@dataclass
class ValidationSet:
    """One `[[validation.extra]]` entry: another stage's held-out split,
    validated alongside this stage's own (e.g. pretraining's during SFT, to
    watch for forgetting). Packed at this run's `training.seq_len`, so its curve
    is consistent within the run, not identical to the other stage's own."""

    name: str = ""
    """Short name for the metrics: `val/<name>/total_loss`, `val/<name>/loss_loop_{k}`."""

    tokenized_stage: str = ""
    """That stage's tokenized folder (`<mixture>/stages/<stage>`); its validation.npy is read."""

    steps: int | None = None
    """Validation microbatches for this set; None uses `validation.steps`."""

    loops: list[int] | None = None
    """Extra loop counts for this set, as `validation.loops` (the max always
    runs, listing it again does not rerun it); None uses `validation.loops`."""


@dataclass
class Validation:
    enable: bool = True
    """Run held-out validation every `freq` steps."""

    local_batch_size: int | None = None
    """Validation microbatch; None uses training.local_batch_size."""

    freq: int = 250
    """Validation frequency, in steps."""

    steps: int = 20
    """Validation microbatches per run (-1 consumes the whole split; can hang
    when ranks disagree on its length)."""

    loops: list[int] = field(default_factory=lambda: [1, 4])
    """Loop counts to also validate at, each logged as `val/loss_loop_{k}`.
    The validation at `loop.inference_loops` always runs (it is
    `val/total_loss`, unchanged) and is logged as its own `val/loss_loop_{k}`
    too; listing it again does not run it twice. Every k reads the same
    validation rows and noise, so only the depth differs. k above
    `loop.train_max_loops` is extrapolation (warned once). Each new k compiles
    one more backbone graph (dynamo's default limit is 8, shared with the
    training graphs); an empty list adds no passes. Ignored without looping."""

    per_source: bool = False
    """Also log the validation loss of each dataset source of a tokenized stage
    (`val/source/<name>/loss`, and `val/source/<name>/loss_loop_{k}` per loop
    count; `val/<set>/source/<name>/...` for `[[validation.extra]]` sets): a
    token-weighted mean over that source's scored tokens in the validation
    slice. Costs one scatter-add per batch and one small all-reduce per pass."""

    dataloader: DataLoader = field(
        default_factory=lambda: DataLoader(num_workers=1, persistent_workers=False)
    )
    """Validation DataLoader configuration"""

    extra: list[ValidationSet] = field(default_factory=list)
    """Other stages' validation splits to validate on as well (tokenized stages
    only). Empty: only this stage's split. They never affect `val/total_loss` or
    best-checkpoint selection."""

    def __post_init__(self):
        assert (
            self.steps > 0 or self.steps == -1
        ), "validation steps must be positive or -1"


@dataclass
class Debug:
    seed: int = 42
    """Base RNG seed. Also seeds the loop-count generator, identically on every
    rank."""

    deterministic: bool = False
    """Use deterministic algorithms wherever possible, may be slower"""

    deterministic_warn_only: bool = False
    """Only warn about ops without deterministic implementations."""

    reseed_rng_each_step: bool = True
    """Reseed torch's RNG to `seed + 1,000,003 * step + 1,000,033 * rank` at
    the top of every step, and the loop-count generator to a function of
    (seed, step). Timesteps, corruption and S are then a pure function of
    (seed, step, rank), so a resumed run reproduces the noise as well as the
    data, and ranks draw different t."""


@dataclass
class EMA:
    """Exponential moving average of the weights, evaluated instead of them."""

    enable: bool = True

    decay: float = 0.999
    """Averaging factor. The horizon is roughly 1/(1 - decay) steps."""

    start_step: int | None = None
    """Step at which averaging begins. None uses `lr_scheduler.warmup_steps`.
    Before this step the shadow tracks the live weights exactly."""


@dataclass
class JobConfig:
    """Default container for training configuration."""

    job: Job = field(default_factory=Job)
    profiling: Profiling = field(default_factory=Profiling)
    metrics: Metrics = field(default_factory=Metrics)
    model: Model = field(default_factory=Model)
    tokenizer: Tokenizer = field(default_factory=Tokenizer)
    diffusion: Diffusion = field(default_factory=Diffusion)
    loop: Loop = field(default_factory=Loop)
    optimizer: Optimizer = field(default_factory=Optimizer)
    lr_scheduler: LRScheduler = field(default_factory=LRScheduler)
    data: Data = field(default_factory=Data)
    training: Training = field(default_factory=Training)
    parallelism: Parallelism = field(default_factory=Parallelism)
    stage: Stage = field(default_factory=Stage)
    checkpoint: Checkpoint = field(default_factory=Checkpoint)
    activation_checkpoint: ActivationCheckpoint = field(
        default_factory=ActivationCheckpoint
    )
    compile: Compile = field(default_factory=Compile)
    quantize: Quantize = field(default_factory=Quantize)
    comm: Comm = field(default_factory=Comm)
    validation: Validation = field(default_factory=Validation)
    debug: Debug = field(default_factory=Debug)
    ema: EMA = field(default_factory=EMA)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def maybe_log(self) -> None:
        if self.job.print_config:
            logger.info(
                f"Running with configs: {json.dumps(self.to_dict(), indent=2, ensure_ascii=False)}"
            )

        if self.job.save_config_file is not None:
            config_file = os.path.join(self.job.dump_folder, self.job.save_config_file)
            if torch.distributed.is_initialized():
                if torch.distributed.get_rank() == 0:
                    os.makedirs(os.path.dirname(config_file), exist_ok=True)
                    with open(config_file, "w") as f:
                        json.dump(self.to_dict(), f, indent=2)
                logger.info(f"Saved job configs to {config_file}")
            else:
                logger.warning(
                    "Job configs logging is disabled due to torch.distributed not initialized."
                )
