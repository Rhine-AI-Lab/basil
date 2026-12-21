"""The eval config: one setting (checkpoint, decode settings) and a task list.

    [eval]       name, tasks, num_fewshot, limit, limit_per_task, shards, gpus,
                 output_dir, builtin_tasks, tasks_dir, allow_code_execution,
                 predict_only
    [model]      run, checkpoint, step, weights
    [inference]  think, loops, decoder, steps_per_block, commit_k, score,
                 temperature, top_p, max_passes, entropy_budget, stop_entropy,
                 tau_max, tau_min, noise_level, dry_multiplier, dry_base,
                 dry_allowed_length, dry_window, max_new_tokens, think_budget,
                 engine, batch_size, elbo_samples, elbo_batch_tokens, elbo_format, seed

Only `eval.tasks` fans out (one job per task, or `eval.shards` jobs per task).
Any other variation is its own config file or a `--set section.key=value`
override, which is recorded and, unless `eval.name` is itself overridden,
appended to the run name so outputs never collide.
"""

from __future__ import annotations

import dataclasses
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalSection:
    name: str = ""
    """Names the output folder: `<output_dir>/<name>/<task>/`."""
    tasks: list[str] = field(default_factory=list)
    """lm-eval task names (generation tasks only); one job per task."""
    num_fewshot: str | int = "default"
    """"default" (the task's own), or an int (0 for zero-shot) for every task."""
    limit: int = 0
    """Samples per task; 0 runs them all."""
    limit_per_task: dict[str, int] = field(default_factory=dict)
    """Per-task exceptions to `limit`, e.g. `{ mmlu_pro = 64, aime24 = 0 }`."""
    shards: int = 1
    """Jobs each task is split into, each on its own idle GPU; the launcher
    merges a task's shards into one result once all of them are done."""
    gpus: list[int] = field(default_factory=list)
    """GPUs the launcher may use; a job starts on one only when it is idle."""
    output_dir: str = "outputs/evals"
    builtin_tasks: bool = False
    """False (default): only our task definitions in `tasks_dir` (original
    problem text, SFT-matched scoring, decontamination-pinned data). True:
    lm-eval's own built-in tasks (their prompt templates and scoring)."""
    tasks_dir: str = ""
    """Folder of task YAMLs (+ utils.py) to load instead of ours; empty (the
    default) is this package's own `eval/tasks/`."""
    allow_code_execution: bool = False
    """Code tasks (HumanEval, MBPP) execute model-written code; opt in explicitly."""
    predict_only: bool = False
    """Generate and save the outputs only, scoring nothing (lm-eval's `predict_only`);
    `src/basil_train/scripts/eval_score.py` scores them later. Code tasks then run no code."""


@dataclass
class ModelSection:
    run: str = ""
    """The training run's dump folder (its config.json restates the model)."""
    checkpoint: str = ""
    """Checkpoint folder holding `step-*` (default: the run's checkpoint.folder)."""
    step: str | int = "last"
    weights: str = "ema"
    """"ema" or "raw"."""


@dataclass
class InferenceSection:
    think: bool = True
    """Think mode (pre-fill `<think>`) or no-think (pre-fill the empty block)."""
    loops: int | None = None
    """Loop count S for every forward (loop.inference_loops); None: the run's."""
    decoder: str = "confidence"
    """"confidence" (generate_l2r), "ancestral" (generate) or "entropy"
    (DecodeEngine.generate_entropy, DiffusionGemma's resampler; engine only)."""
    steps_per_block: int = 32
    """Ancestral: denoising passes per block."""
    commit_k: int = 1
    """Confidence: positions committed per pass."""
    score: str = "top1"
    """Confidence: "top1", "margin" or "entropy"; "left" (engine only)
    commits by position, each block strictly left to right."""
    temperature: float = 0.0
    top_p: float = 1.0
    """Nucleus of the draws: every decoder (entropy: of each pass's tau-tempered
    distribution, which replaces `temperature`)."""
    max_passes: int = 0
    """Entropy: pass budget per block; 0 is the block size."""
    entropy_budget: float = 0.1
    """Entropy: cumulative entropy (nats) of the draws one pass keeps."""
    stop_entropy: float = 0.005
    """Entropy: a settled block's mean entropy, at or below which it stops."""
    tau_max: float = 0.8
    tau_min: float = 0.4
    """Entropy: the temperature runs linearly from tau_max to tau_min."""
    noise_level: str = "kept"
    """Entropy: alpha from the block's clean fraction ("kept") or the pass
    count ("schedule")."""
    dry_multiplier: float = 0.0
    """Confidence: DRY repetition penalty (duo.engine.RepetitionPenalty) --
    a token extending an n-token copy of earlier answer text loses
    dry_multiplier * dry_base ** (n - dry_allowed_length); 0 is off."""
    dry_base: float = 1.75
    dry_allowed_length: int = 4
    dry_window: int = 2048
    """Confidence: answer tokens searched for earlier copies."""
    max_new_tokens: int = 4096
    """Generation budget for every task (overrides the task's own)."""
    think_budget: int = 0
    """Think mode: close the think block after this many tokens if the model
    has not (`DecodeEngine`'s `think_budget`); 0 never forces it. Engine only."""
    engine: bool = True
    """Decode with `duo.engine.DecodeEngine` (continuous batching over every
    request of the job); false: `duo.sampler`, `batch_size` at a time."""
    batch_size: int = 32
    """Requests decoded at once: the engine's slots, or the sampler's batch."""
    elbo_samples: int = 128
    """Multiple-choice (loglikelihood) tasks: Monte-Carlo samples of the ELBO
    per option (duo.likelihood; 128 as in LLaDA's harness)."""
    elbo_batch_tokens: int = 131072
    """Multiple-choice tasks: tokens per forward (rows x row length)."""
    elbo_format: str = "raw"
    """Multiple-choice tasks: "raw" scores lm-eval's context and continuation
    as plain text; "chat" lays each option out as a no-think SFT row -- the
    context (its "Question:" / "Answer:" scaffold dropped) as the user turn,
    the option as the answer, `<|im_end|>` included, left-padded as SFT."""
    seed: int = 1234


@dataclass
class EvalConfig:
    eval: EvalSection = field(default_factory=EvalSection)
    model: ModelSection = field(default_factory=ModelSection)
    inference: InferenceSection = field(default_factory=InferenceSection)
    overrides: list[str] = field(default_factory=list)
    """The `--set` overrides applied on top of the file, in order."""
    source: str = ""
    """The config file this was read from."""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def task_limit(self, task: str) -> int:
        """Samples to run for `task`; 0 is all of them."""
        return int(self.eval.limit_per_task.get(task, self.eval.limit))

    @property
    def fewshot(self) -> int | None:
        """num_fewshot as lm-eval takes it: None for the task default."""
        return None if self.eval.num_fewshot == "default" else int(self.eval.num_fewshot)


_SECTIONS = {"eval": EvalSection, "model": ModelSection, "inference": InferenceSection}


def _parse_value(text: str) -> Any:
    """A `--set` value as TOML (`1`, `false`, `"x"`, `[0, 1]`), else a string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def _slug(override: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", override.split(".", 1)[-1])


def load_config(path: str | Path, overrides: list[str] | None = None) -> EvalConfig:
    """Read a config file, apply `section.key=value` overrides, and validate."""
    data = tomllib.loads(Path(path).read_text())
    unknown = set(data) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"unknown config sections {sorted(unknown)}; expected {list(_SECTIONS)}")
    overrides = list(overrides or [])
    for item in overrides:
        key, sep, value = item.partition("=")
        section, dot, name = key.strip().partition(".")
        if not sep or not dot or section not in _SECTIONS:
            raise ValueError(f"--set expects section.key=value with section in {list(_SECTIONS)}, got {item!r}")
        data.setdefault(section, {})[name.strip()] = _parse_value(value.strip())
    sections = {}
    for name, cls in _SECTIONS.items():
        values = data.get(name, {})
        fields = {f.name for f in dataclasses.fields(cls)}
        bad = set(values) - fields
        if bad:
            raise ValueError(f"[{name}] has unknown keys {sorted(bad)}; expected {sorted(fields)}")
        sections[name] = cls(**values)
    cfg = EvalConfig(**sections, overrides=overrides, source=str(path))
    # Overrides that change the setting change the name too, unless named.
    if overrides and not any(o.split("=", 1)[0].strip() == "eval.name" for o in overrides):
        setting = [o for o in overrides
                   if not o.startswith(("eval.gpus", "eval.tasks", "eval.shards"))]
        if setting:
            cfg.eval.name = "+".join([cfg.eval.name] + [_slug(o) for o in setting])
    validate(cfg)
    return cfg


def validate(cfg: EvalConfig) -> None:
    e, m, i = cfg.eval, cfg.model, cfg.inference
    if not e.name or not re.fullmatch(r"[A-Za-z0-9_.=+-]+", e.name):
        raise ValueError(f"eval.name must be a non-empty filesystem-safe name, got {e.name!r}")
    if not e.tasks or len(set(e.tasks)) != len(e.tasks):
        raise ValueError(f"eval.tasks must be a non-empty list without repeats, got {e.tasks}")
    if not (e.num_fewshot == "default" or (isinstance(e.num_fewshot, int) and e.num_fewshot >= 0)):
        raise ValueError(f'eval.num_fewshot must be "default" or an int >= 0, got {e.num_fewshot!r}')
    if e.limit < 0:
        raise ValueError(f"eval.limit must be >= 0, got {e.limit}")
    if not isinstance(e.limit_per_task, dict):
        raise ValueError(f"eval.limit_per_task must be a table, got {e.limit_per_task!r}")
    stray = set(e.limit_per_task) - set(e.tasks)
    if stray:
        raise ValueError(f"eval.limit_per_task names tasks not in eval.tasks: {sorted(stray)}")
    if any(not isinstance(v, int) or v < 0 for v in e.limit_per_task.values()):
        raise ValueError(f"eval.limit_per_task values must be ints >= 0, got {e.limit_per_task}")
    if not isinstance(e.shards, int) or e.shards < 1:
        raise ValueError(f"eval.shards must be an int >= 1, got {e.shards!r}")
    if not m.run:
        raise ValueError("model.run (the training run's dump folder) is required")
    if m.weights not in ("ema", "raw"):
        raise ValueError(f'model.weights must be "ema" or "raw", got {m.weights!r}')
    if i.decoder not in ("confidence", "ancestral", "entropy"):
        raise ValueError(f'inference.decoder must be "confidence", "ancestral" or "entropy", '
                         f"got {i.decoder!r}")
    if i.decoder == "entropy" and not i.engine:
        raise ValueError('inference.decoder = "entropy" needs inference.engine = true')
    if i.dry_multiplier < 0 or i.dry_base < 1 or i.dry_allowed_length < 1 or i.dry_window < 1:
        raise ValueError("need dry_multiplier >= 0, dry_base >= 1, dry_allowed_length "
                         "and dry_window >= 1")
    if i.dry_multiplier and (not i.engine or i.decoder != "confidence"):
        raise ValueError("the DRY penalty needs the engine's confidence decoder "
                         '(engine = true, decoder = "confidence")')
    if i.noise_level not in ("kept", "schedule"):
        raise ValueError(f'inference.noise_level must be "kept" or "schedule", got {i.noise_level!r}')
    if (i.max_passes < 0 or i.entropy_budget < 0 or i.stop_entropy < 0
            or not 0 < i.tau_min <= i.tau_max):
        raise ValueError("need max_passes, entropy_budget, stop_entropy >= 0 and "
                         "0 < tau_min <= tau_max")
    if i.score not in ("top1", "margin", "entropy", "left"):
        raise ValueError(f"inference.score must be top1, margin, entropy or left, got {i.score!r}")
    if i.score == "left" and not i.engine:
        raise ValueError('inference.score = "left" needs inference.engine = true')
    if i.loops is not None and i.loops < 1:
        raise ValueError(f"inference.loops must be >= 1, got {i.loops}")
    for name in ("steps_per_block", "commit_k", "max_new_tokens", "batch_size"):
        if getattr(i, name) < 1:
            raise ValueError(f"inference.{name} must be >= 1, got {getattr(i, name)}")
    if i.elbo_samples < 1 or i.elbo_batch_tokens < 1:
        raise ValueError("inference.elbo_samples and elbo_batch_tokens must be >= 1")
    if i.elbo_format not in ("raw", "chat"):
        raise ValueError(f'inference.elbo_format must be "raw" or "chat", got {i.elbo_format!r}')
    if i.think_budget < 0:
        raise ValueError(f"inference.think_budget must be >= 0, got {i.think_budget}")
    if i.think_budget and not i.engine:
        raise ValueError("inference.think_budget needs inference.engine = true")
    if i.think_budget and not i.think:
        raise ValueError("inference.think_budget applies to think mode only")
    if not 0.0 < i.top_p <= 1.0 or i.temperature < 0.0:
        raise ValueError(f"need 0 < top_p <= 1 and temperature >= 0, got {i.top_p}, {i.temperature}")
