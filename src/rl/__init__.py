"""Basil-1B Post-Training Suite: Clipped GDSD RL, Dual-Mode SFT, SVD Polar Merging, and TSD."""
from .duo_loss import duo_loss, fused_linear_duo_loss, pytorch_duo_loss, triton_duo_loss
from .gdsd import advantages, gdsd_loss
from .lora import LoRALinear, apply_lora, merged_state_dict
from .merge import is_backbone_2d, is_control_tensor, svd_polar_merge, weight_soup
from .model import (
    IGNORE_INDEX,
    BasilConfig,
    BasilInference,
    BasilModel,
    LogLinearNoise,
    apply_delta,
    load_basil_checkpoint,
    load_delta,
    save_basil_checkpoint,
    save_delta,
)
from .policy import BasilPolicy
from .rewards import math_reward, reward_batch, unified_reward

__all__ = [
    "BasilConfig",
    "BasilInference",
    "BasilModel",
    "BasilPolicy",
    "IGNORE_INDEX",
    "LoRALinear",
    "LogLinearNoise",
    "advantages",
    "apply_delta",
    "apply_lora",
    "duo_loss",
    "fused_linear_duo_loss",
    "gdsd_loss",
    "is_backbone_2d",
    "is_control_tensor",
    "load_basil_checkpoint",
    "load_delta",
    "math_reward",
    "merged_state_dict",
    "pytorch_duo_loss",
    "reward_batch",
    "save_basil_checkpoint",
    "save_delta",
    "svd_polar_merge",
    "triton_duo_loss",
    "unified_reward",
    "weight_soup",
]
