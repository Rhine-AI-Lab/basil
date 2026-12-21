# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import os
import re
import sys
from dataclasses import fields, is_dataclass
from typing import Any, Type, get_args

import tomllib
import tyro

from basil_train.titan.tools.logging import logger

from .job_config import JobConfig

_CONFIG_FILE_KEYS = ("--job.config_file", "--job.config-file")
_UNEXPANDED = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")


class ConfigManager:
    """
    Parses, merges, and validates a JobConfig from TOML and CLI sources.

    Configuration precedence:
        CLI args > later TOML files > earlier TOML files > JobConfig defaults

    `--job.config_file` may be given more than once (a flavor config, then a
    stage config). The files are deep-merged in order: tables merge key by key,
    and any other value -- lists such as `[[data.sources]]` included --
    replaces the earlier one whole. `$VAR` / `${VAR}` in any string field
    (from a default, a TOML or the CLI) is expanded from the environment; an
    unset variable is an error, so `TOKENIZER_PATH` must be set unless
    `model.tokenizer_path` is given.

    CLI arguments use the format <section>.<key> to map to TOML entries.
    """

    def __init__(self, config_cls: Type[JobConfig] = JobConfig):
        self.config_cls = config_cls
        self.config: JobConfig = config_cls()
        self.register_tyro_rules(custom_registry)

    def parse_args(self, args: list[str] = sys.argv[1:]) -> JobConfig:
        config_files, args = self._split_config_files(list(args))
        toml_values: dict[str, Any] = {}
        for path in config_files:
            toml_values = deep_merge(toml_values, self._load_toml(path))

        base_config = (
            self._dict_to_dataclass(self.config_cls, toml_values)
            if toml_values
            else self.config_cls()
        )

        self.config = tyro.cli(
            self.config_cls, args=args, default=base_config, registry=custom_registry
        )
        self.config.job.config_file = config_files
        # After parsing, so defaults, TOML values and CLI overrides all expand.
        expand_dataclass(self.config)

        self._validate_config()
        apply_stage(self.config)
        return self.config

    @staticmethod
    def _split_config_files(args: list[str]) -> tuple[list[str], list[str]]:
        """Pull every `--job.config_file` out of `args`, keeping their order."""
        files, rest = [], []
        i = 0
        while i < len(args):
            arg = args[i]
            key = arg.split("=", 1)[0]
            if key in _CONFIG_FILE_KEYS:
                if "=" in arg:
                    files.append(arg.split("=", 1)[1])
                else:
                    if i + 1 >= len(args):
                        raise ValueError(f"{arg} needs a path")
                    files.append(args[i + 1])
                    i += 1
            else:
                rest.append(arg)
            i += 1
        return files, rest

    @staticmethod
    def _load_toml(path: str) -> dict[str, Any]:
        try:
            with open(path, "rb") as f:
                return tomllib.load(f)
        except (FileNotFoundError, tomllib.TOMLDecodeError):
            logger.exception(f"Error while loading config file: {path}")
            raise

    def _dict_to_dataclass(self, cls, data: dict[str, Any]) -> Any:
        """Convert dictionary to dataclass, handling nested structures."""
        if not is_dataclass(cls):
            return data

        valid_fields = set(f.name for f in fields(cls))
        if invalid_fields := set(data) - valid_fields:
            raise ValueError(
                f"Invalid field names in {cls.__name__} data: {invalid_fields}.\n"
                "Please modify your .toml config file or override these fields from the command line.\n"
                "Run `basil-train --help` to read all valid fields."
            )

        return cls(**{
            f.name: self._convert(f.type, data[f.name])
            for f in fields(cls) if f.name in data
        })

    def _convert(self, type_hint, value: Any) -> Any:
        """A TOML value as the field's type: a table becomes its dataclass, and
        an array of tables (`[[data.sources]]`) a list of its dataclass."""
        if isinstance(value, dict) and is_dataclass(type_hint):
            return self._dict_to_dataclass(type_hint, value)
        if isinstance(value, list) and value and isinstance(value[0], dict):
            (item_type, *_) = get_args(type_hint) or (None,)
            if is_dataclass(item_type):
                return [self._dict_to_dataclass(item_type, item) for item in value]
        return value

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.training.seq_len % cfg.diffusion.block_size:
            raise ValueError(
                f"training.seq_len ({cfg.training.seq_len}) must be a multiple "
                f"of diffusion.block_size ({cfg.diffusion.block_size})"
            )
        names = [s.name for s in cfg.validation.extra]
        if len(set(names)) != len(names) or not all(
            n and n.replace("_", "").replace("-", "").isalnum() for n in names
        ):
            raise ValueError(
                f"validation.extra names must be unique, non-empty and made of letters, "
                f"digits, '_' or '-', got {names}"
            )
        for extra in cfg.validation.extra:
            if not extra.tokenized_stage:
                raise ValueError(f"validation.extra {extra.name!r} needs a tokenized_stage")
            if extra.steps is not None and extra.steps < 1 and extra.steps != -1:
                raise ValueError(f"validation.extra {extra.name!r}: steps must be > 0 or -1")
            if extra.loops is not None and any(int(k) < 1 for k in extra.loops):
                raise ValueError(f"validation.extra {extra.name!r}: loops must all be >= 1")
        drop = [cfg.data.reasoning_drop_prob, *cfg.data.reasoning_drop_by_source.values()]
        if any(not 0.0 <= float(q) <= 1.0 for q in drop):
            raise ValueError(f"reasoning drop probabilities must lie in [0, 1], got {drop}")
        bad_loops = [k for k in cfg.validation.loops if int(k) < 1]
        if bad_loops:
            raise ValueError(f"validation.loops must all be >= 1, got {cfg.validation.loops}")
        if cfg.data.tokenized_stage and cfg.data.sources:
            raise ValueError(
                "data.tokenized_stage and data.sources are both set: a tokenized "
                "stage's plan already fixes its documents, so drop the sources"
            )
        if cfg.data.tokenized_stage and cfg.data.streaming:
            raise ValueError("data.streaming reads parquet sources, not a tokenized stage")
        if cfg.data.streaming and (cfg.checkpoint.enable or cfg.validation.enable):
            raise ValueError(
                "data.streaming is for throughput checks only (no shuffle, no exact "
                "resume, no validation split): disable checkpoint and validation"
            )
        if cfg.stage.init_from and not cfg.stage.init_weights:
            raise ValueError(
                "stage.init_from is set, so stage.init_weights must say which "
                "weights it provides: 'raw' or 'ema' (there is no default)"
            )
        if cfg.stage.init_weights and not cfg.stage.init_from:
            raise ValueError("stage.init_weights is set but stage.init_from is empty")
        if cfg.stage.init_weights == "ema" and not cfg.ema.enable:
            # Not an error in principle -- the previous stage owns the shadow --
            # but loading the EMA into a run that then discards it is almost
            # always a config slip worth a warning.
            logger.warning("stage.init_weights = 'ema' while ema.enable = false")

    @staticmethod
    def register_tyro_rules(registry: tyro.constructors.ConstructorRegistry) -> None:
        @registry.primitive_rule
        def list_str_rule(type_info: tyro.constructors.PrimitiveTypeInfo):
            """Support for comma separated string parsing"""
            if type_info.type != list[str]:
                return None
            return tyro.constructors.PrimitiveConstructorSpec(
                nargs=1,
                metavar="A,B,C,...",
                instance_from_str=lambda args: args[0].split(","),
                is_instance=lambda instance: all(isinstance(i, str) for i in instance),
                str_from_instance=lambda instance: [",".join(instance)],
            )


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """`override` on top of `base`: tables merge recursively, all else replaces."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def expand_env(value: Any) -> Any:
    """Expand `~`, `$VAR` and `${VAR}` in every string; an unset VAR raises."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str) and ("$" in value or value.startswith("~")):
        expanded = os.path.expanduser(os.path.expandvars(value))
        missing = _UNEXPANDED.findall(expanded)
        if missing:
            raise ValueError(
                f"config value {value!r} uses unset environment variable(s) "
                f"{', '.join(missing)}"
            )
        return expanded
    return value


def expand_dataclass(obj: Any) -> None:
    """`expand_env` on every string (and list/dict of strings) field, in place."""
    for f in fields(obj):
        value = getattr(obj, f.name)
        if is_dataclass(value):
            expand_dataclass(value)
        elif isinstance(value, list) and value and is_dataclass(value[0]):
            for item in value:
                expand_dataclass(item)
        elif isinstance(value, (str, list, dict)):
            setattr(obj, f.name, expand_env(value))


def resolve_init_from(init_from: str) -> str:
    """The folder a stage warm-starts from.

    * `.../step-<n>`: a trainer checkpoint step, as given.
    * `.../step-last`: the latest complete step in that checkpoint folder.
    * a folder holding `model.safetensors`: a released checkpoint, as given.
    * `org/repo` or `org/repo@revision`: a Hugging Face checkpoint, downloaded
      (or found in the local cache) and returned as its local folder; a folder
      of a repo works too, `org/repo/path/to/folder[@revision]`.
    """
    local = os.path.expanduser(init_from)
    if not os.path.exists(local) and _looks_like_hub_id(init_from):
        from basil_infer.model import resolve_checkpoint_dir

        repo, _, revision = init_from.partition("@")
        return str(resolve_checkpoint_dir(repo, revision=revision or None))
    parent, name = os.path.split(init_from.rstrip("/"))
    if name != "step-last":
        return init_from
    if not os.path.isdir(parent):
        raise FileNotFoundError(f"stage.init_from: {parent} does not exist")
    steps = [
        int(m.group(1))
        for entry in os.listdir(parent)
        if (m := re.fullmatch(r"step-(\d+)", entry))
        and os.path.isfile(os.path.join(parent, entry, ".metadata"))
    ]
    if not steps:
        raise FileNotFoundError(f"stage.init_from: no complete step-* folder in {parent}")
    return os.path.join(parent, f"step-{max(steps)}")


def _looks_like_hub_id(value: str) -> bool:
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+(/[\w.-]+)*(@[\w./-]+)?", value)) and not value.startswith((".", "~", "/"))


def apply_stage(config: JobConfig) -> None:
    """Translate `[stage]` into the checkpointer's warm-start settings.

    A stage starts from the previous stage's weights only: everything else --
    optimizer, scheduler, data position, step, EMA -- starts fresh from this
    stage's config. The checkpointer reads `initial_load_path` only when the
    stage's own folder holds no checkpoint, so a crash mid-stage resumes the
    stage's full state rather than redoing the handoff.
    """
    stage = config.stage
    if not stage.init_from:
        if not config.model.tokenizer_path:
            raise ValueError("model.tokenizer_path is empty and there is no stage.init_from to take it from")
        return
    path = resolve_init_from(stage.init_from)
    if not config.model.tokenizer_path:
        # A released checkpoint ships its tokenizer; use it.
        bundled = os.path.join(path, "tokenizer")
        if not os.path.isfile(os.path.join(bundled, "tokenizer.json")):
            raise ValueError(
                f"model.tokenizer_path is empty and {path} has no tokenizer/ folder; "
                "set model.tokenizer_path (or TOKENIZER_PATH)"
            )
        config.model.tokenizer_path = bundled
        logger.info(f"Using the tokenizer of {stage.init_from}: {bundled}")
    config.checkpoint.initial_load_path = path
    config.checkpoint.initial_load_weights = stage.init_weights
    config.checkpoint.initial_load_allow_partial = stage.allow_new_params
    logger.info(
        f"Stage {stage.name or '(unnamed)'}: initialising from {stage.init_weights} "
        f"weights at {path}"
    )


# Initialize the custom registry for tyro
custom_registry = tyro.constructors.ConstructorRegistry()
