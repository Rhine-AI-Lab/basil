# coding=utf-8
# Copyright 2026 Rhine AI Lab, University of Basel. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Basil DuoDiT configuration for Hugging Face Transformers."""
from __future__ import annotations

from transformers.configuration_utils import PretrainedConfig


class BasilConfig(PretrainedConfig):
    """Configuration class for [`BasilForCausalLM`].

    Stores all native Basil DuoDiT architecture, block-diffusion schedule, and looped-depth
    fields while exposing standard Hugging Face ``attribute_map`` aliases (``hidden_size``,
    ``num_hidden_layers``, ``num_attention_heads``, ``max_position_embeddings``).
    """

    model_type = "basil_duodit"
    attribute_map = {
        "hidden_size": "dim",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "max_position_embeddings": "max_seq_len",
    }

    def __init__(
        self,
        vocab_size: int = 65536,
        dim: int = 2048,
        n_layers: int = 14,
        n_heads: int = 32,
        cond_dim: int = 128,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        adaLN: bool = True,
        rotary_base: int = 500000,
        max_seq_len: int = 16384,
        pad_token_id: int = 1,
        eos_token_id: int = 3,
        bos_token_id: int | None = None,
        block_size: int = 32,
        noise_schedule: str = "log-linear",
        noise_eps: float = 1e-3,
        sampling_eps: float = 1e-3,
        sampling_use_float64: bool = True,
        causal_x0: bool = False,
        causal_xt: bool = False,
        align_prompt_to_block: bool = True,
        loophole: bool = True,
        loop_layers: list[int] | None = None,
        loop_train_max_loops: int = 4,
        loop_inference_loops: int = 4,
        loop_seed: int = 42,
        loop_iter_conditioning: bool = False,
        loop_input_injection: str | None = "prelude",
        loop_state_init: str = "noise",
        special_tokens: dict[str, str] | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.vocab_size = int(vocab_size)
        self.dim = int(kwargs.pop("hidden_size", dim))
        self.n_layers = int(kwargs.pop("num_hidden_layers", n_layers))
        self.n_heads = int(kwargs.pop("num_attention_heads", n_heads))
        self.cond_dim = int(cond_dim)
        self.mlp_ratio = int(mlp_ratio)
        self.dropout = float(dropout)
        self.adaLN = bool(adaLN)
        self.rotary_base = int(rotary_base)
        self.max_seq_len = int(kwargs.pop("max_position_embeddings", max_seq_len))
        self.block_size = int(block_size)
        self.noise_schedule = str(noise_schedule)
        self.noise_eps = float(noise_eps)
        self.sampling_eps = float(sampling_eps)
        self.sampling_use_float64 = bool(sampling_use_float64)
        self.causal_x0 = bool(causal_x0)
        self.causal_xt = bool(causal_xt)
        self.align_prompt_to_block = bool(align_prompt_to_block)
        self.loophole = bool(loophole)
        self.loop_layers = [2, 3, 4, 5, 6] if loop_layers is None else [int(i) for i in loop_layers]
        self.loop_train_max_loops = int(loop_train_max_loops)
        self.loop_inference_loops = int(loop_inference_loops)
        self.loop_seed = int(loop_seed)
        self.loop_iter_conditioning = bool(loop_iter_conditioning)
        self.loop_input_injection = loop_input_injection
        self.loop_state_init = str(loop_state_init)
        self.special_tokens = (
            dict(special_tokens)
            if special_tokens is not None
            else {
                "im_start": "<|im_start|>",
                "im_end": "<|im_end|>",
                "think": "<think>",
                "think_end": "</think>",
                "eos": "<|endoftext|>",
                "pad": "<|pad|>",
            }
        )
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def intermediate_size(self) -> int:
        return self.mlp_ratio * self.dim


__all__ = ["BasilConfig"]
