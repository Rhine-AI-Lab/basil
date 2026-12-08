"""Standalone minimal fast inference engine for Basil-1B (Block-Diffusion LLM)."""

from .batched_engine import BatchedStats, ContinuousBatchedBasilEngine
from .dag_engine import DAG_PRESETS, TreeSigmaFastBlockEngine, TreeStats, generate_dag_tree
from .fast_engine import SigmaFastBlockEngine
from .model import BasilConfig, BasilInference, BasilModel, X0KVCache, load_basil_checkpoint, resolve_checkpoint_dir
from .res_sampler import RESStats, generate_res
from .samplers import (
    DECODE_PRESETS,
    HybridStats,
    generate,
    generate_ancestral,
    generate_eb_ssd,
    generate_gated_orderfree,
    generate_stepwise,
)

__all__ = [
    "BasilConfig",
    "BasilInference",
    "BasilModel",
    "BatchedStats",
    "ContinuousBatchedBasilEngine",
    "DAG_PRESETS",
    "DECODE_PRESETS",
    "HybridStats",
    "RESStats",
    "SigmaFastBlockEngine",
    "TreeSigmaFastBlockEngine",
    "TreeStats",
    "X0KVCache",
    "generate",
    "generate_ancestral",
    "generate_dag_tree",
    "generate_eb_ssd",
    "generate_gated_orderfree",
    "generate_res",
    "generate_stepwise",
    "load_basil_checkpoint",
    "resolve_checkpoint_dir",
]
