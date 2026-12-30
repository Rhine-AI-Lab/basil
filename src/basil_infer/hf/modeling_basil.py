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
"""Standalone Hugging Face Transformers modeling & generation for Basil-1B DuoDiT.

This module is self-contained (requires only ``torch`` and ``transformers``) and matches the exact
``backbone.*`` parameter layout of ``Rhine-AI/basil-1b`` and ``Rhine-AI/basil-1b-tsd`` so checkpoints
load with zero missing or unexpected keys via ``AutoModel``, ``AutoModelForCausalLM``, and
``AutoModelForMaskedLM``, work directly with ``peft`` LoRA adapters, and support ``model.generate()``.

For peak H200 throughput (FP8 kernels, CUDA graphs, and speculative decoders such as ``lossless``,
``prefix_eb``, and ``gated_of``), use the native inference package ``basil-infer`` from
https://github.com/Rhine-AI-Lab/basil.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput

try:
    from transformers.generation.utils import GenerateDecoderOnlyOutput
except ImportError:  # pragma: no cover
    @dataclass
    class GenerateDecoderOnlyOutput(ModelOutput):
        sequences: Optional[torch.LongTensor] = None

from .configuration_basil import BasilConfig

IGNORE_INDEX = -100


class LogLinearNoise(nn.Module):
    """Log-linear uniform-state diffusion noise schedule: ``alpha(t) = 1 - (1 - eps) * t``."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = float(eps)

    def alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - (1.0 - self.eps) * t

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.alpha_t(t)
        dalpha = torch.full_like(alpha, -(1.0 - self.eps))
        return dalpha, alpha


class X0KVCache:
    """Clean-stream (``x0``) KV cache indexed by execution schedule step."""

    __slots__ = ("slots", "length")

    def __init__(self):
        self.slots: list[list[torch.Tensor]] | None = None
        self.length = 0

    def past(self) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        return None if self.slots is None else [(s[0], s[1]) for s in self.slots]

    def extend(self, new_kvs: list[tuple[torch.Tensor, torch.Tensor]], count: int) -> None:
        if self.slots is None:
            self.slots = [[k, v] for k, v in new_kvs]
        else:
            for slot, (k, v) in zip(self.slots, new_kvs):
                slot[0] = torch.cat([slot[0], k], dim=2)
                slot[1] = torch.cat([slot[1], v], dim=2)
        self.length += count


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def _bias_dropout_add_scale(
    x: torch.Tensor,
    bias: Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: Optional[torch.Tensor],
    prob: float,
    training: bool,
) -> torch.Tensor:
    out = x + bias if bias is not None else x
    out = scale * F.dropout(out, p=prob, training=training)
    return residual + out if residual is not None else out


def _adaLN_chunk(modulation: torch.Tensor, n_chunks: int):
    if modulation.ndim == 3:
        return modulation.chunk(n_chunks, dim=-1)
    if modulation.ndim == 2:
        return modulation[:, None].chunk(n_chunks, dim=-1)
    raise ValueError(f"Unexpected conditioning rank {modulation.ndim}")


def _expand_compact_modulation(modulation: torch.Tensor, cond_index: Optional[torch.Tensor]) -> torch.Tensor:
    if cond_index is None:
        return modulation
    total_seq = cond_index.shape[1]
    seq_len = total_seq // 2
    n_blocks = modulation.shape[1] - 1
    block_size = (seq_len + n_blocks - 1) // n_blocks
    clean = modulation[:, :1].expand(-1, seq_len, -1)
    noisy = modulation[:, 1:].repeat_interleave(block_size, dim=1, output_size=n_blocks * block_size)
    return torch.cat((clean, noisy[:, :seq_len]), dim=1)


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False) if x.is_cuda else _nullcontext():
            return F.layer_norm(x, [self.dim], self.weight.to(x.dtype))


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _gelu_mlp(dim: int, mlp_ratio: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, mlp_ratio * dim, bias=True),
        nn.GELU(approximate="tanh"),
        nn.Linear(mlp_ratio * dim, dim, bias=True),
    )


class Rotary(nn.Module):
    """Rotary embeddings computed from explicit per-document position ids."""

    def __init__(self, dim: int, base: int = 500000):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids: torch.Tensor, dtype: Optional[torch.dtype] = None):
        # Always compute in float32 even if from_pretrained(..., torch_dtype=bfloat16) cast buffers.
        if self.inv_freq.dtype == torch.float32:
            inv_freq = self.inv_freq
        else:
            inv_freq = 1.0 / (
                float(self.base)
                ** (torch.arange(0, self.dim, 2, device=position_ids.device, dtype=torch.float32) / self.dim)
            )
        freqs = position_ids.to(torch.float32)[..., None] * inv_freq
        cos, sin = freqs.cos()[:, :, None, :], freqs.sin()[:, :, None, :]
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class DDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, adaLN: bool, cond_dim: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.adaLN = adaLN
        self.dropout = dropout

        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = _gelu_mlp(dim, mlp_ratio)

        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def forward(
        self,
        x: torch.Tensor,
        rotary_cos_sin: tuple[torch.Tensor, torch.Tensor],
        c: Optional[torch.Tensor] = None,
        *,
        attn_mask: Optional[torch.Tensor] = None,
        cond_index: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        batch, seq, _ = x.shape
        x_skip = x
        x = self.norm1(x)

        if self.adaLN:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _adaLN_chunk(
                self.adaLN_modulation(c), 6
            )
            shift_msa = _expand_compact_modulation(shift_msa, cond_index)
            scale_msa = _expand_compact_modulation(scale_msa, cond_index)
            x = _modulate(x, shift_msa, scale_msa)

        qkv = self.attn_qkv(x).view(batch, seq, 3, self.n_heads, -1)
        with torch.amp.autocast("cuda", enabled=False) if qkv.is_cuda else _nullcontext():
            cos, sin = rotary_cos_sin
            cos = cos.to(qkv.dtype)
            sin = sin.to(qkv.dtype)
            q = _apply_rotary(qkv[:, :, 0], cos, sin).to(qkv.dtype)
            k = _apply_rotary(qkv[:, :, 1], cos, sin).to(qkv.dtype)
        v = qkv[:, :, 2]
        q, k, v = q.to(v.dtype), k.to(v.dtype), v.to(v.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        new_kv = (k, v) if return_kv else None
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(batch, seq, -1)

        if self.adaLN:
            gate_msa = _expand_compact_modulation(gate_msa, cond_index)
            shift_mlp = _expand_compact_modulation(shift_mlp, cond_index)
            scale_mlp = _expand_compact_modulation(scale_mlp, cond_index)
            x = _bias_dropout_add_scale(self.attn_out(attn), None, gate_msa, x_skip, self.dropout, self.training)
            gate_mlp = _expand_compact_modulation(gate_mlp, cond_index)
            x = _bias_dropout_add_scale(
                self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp)),
                None,
                gate_mlp,
                x,
                self.dropout,
                self.training,
            )
        else:
            scale = torch.ones(1, device=x.device, dtype=x.dtype)
            x = _bias_dropout_add_scale(self.attn_out(attn), None, scale, x_skip, self.dropout, self.training)
            x = _bias_dropout_add_scale(self.mlp(self.norm2(x)), None, scale, x, self.dropout, self.training)

        return (x, new_kv) if return_kv else x


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        shape = t.shape
        features = self.timestep_embedding(t.reshape(-1), self.frequency_embedding_size)
        features = features.to(self.mlp[0].weight.dtype)
        return self.mlp(features).reshape(*shape, -1)


class EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_dim: int):
        super().__init__()
        self.vocab_dim = vocab_dim
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.embedding)


class FinalNorm(nn.Module):
    def __init__(self, hidden_size: int, cond_dim: int, adaLN: bool):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.adaLN = adaLN
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None, cond_index: Optional[torch.Tensor] = None):
        x = self.norm_final(x)
        if self.adaLN:
            shift, scale = _adaLN_chunk(self.adaLN_modulation(c), 2)
            shift = _expand_compact_modulation(shift, cond_index)
            scale = _expand_compact_modulation(scale, cond_index)
            x = _modulate(x, shift, scale)
        return x


class DiagonalWrite(nn.Module):
    CLOSED_GATE = -5.0

    def __init__(self, dim: int, open_gate: bool = False):
        super().__init__()
        self.open_gate = open_gate
        self.proj = nn.Linear(dim, dim, bias=False)
        self.log_rate = nn.Parameter(torch.zeros(dim))
        self.gate = nn.Parameter(torch.zeros(dim))
        self.reset_gate()

    @torch.no_grad()
    def reset_gate(self) -> None:
        self.log_rate.zero_()
        self.gate.fill_(0.0 if self.open_gate else self.CLOSED_GATE)
        if not self.open_gate:
            self.proj.weight.zero_()

    def forward(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        delta = F.softplus(self.gate)
        alpha = torch.exp(-delta * torch.exp(self.log_rate))
        return alpha * z + delta * self.proj(v)


class LoopholeNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False) if latent.is_cuda else _nullcontext():
            return F.layer_norm(latent, [self.dim], self.weight.to(latent.dtype), None, self.eps)


class DiTBackbone(nn.Module):
    """Exact DuoDiT backbone matching ``Rhine-AI/basil-1b`` checkpoint keys."""

    def __init__(self, config: BasilConfig):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.hidden_size = config.dim
        self.n_heads = config.n_heads
        self.adaLN = config.adaLN

        self.tok_embeddings = EmbeddingLayer(config.dim, config.vocab_size)
        self.sigma_map = TimestepEmbedder(config.cond_dim) if config.adaLN else None
        self.rotary_emb = Rotary(config.dim // config.n_heads, base=config.rotary_base)

        self.layers = nn.ModuleDict(
            {
                str(i): DDiTBlock(
                    config.dim,
                    config.n_heads,
                    config.adaLN,
                    cond_dim=config.cond_dim,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                )
                for i in range(config.n_layers)
            }
        )
        self.norm = FinalNorm(config.dim, config.cond_dim, config.adaLN)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.output.weight.data.zero_()
        self.loophole_norm = LoopholeNorm(config.dim) if config.loophole else None

        self.loop_layers: list[int] | None = None
        self.train_max_loops = 1
        self.inference_loops = 1
        self.last_num_loops = 1
        self._loop_rng: torch.Generator | None = None
        self.loop_injection = None
        self.loop_state_init = "input"
        self.loop_map = None
        self.loop_write = None

        if config.loop_layers:
            self.loop_layers = [int(i) for i in config.loop_layers]
            self.train_max_loops = int(config.loop_train_max_loops)
            self.inference_loops = int(config.loop_inference_loops)
            self._loop_rng = torch.Generator().manual_seed(int(config.loop_seed))
            self.loop_injection = config.loop_input_injection
            self.loop_state_init = str(config.loop_state_init)
            if config.loop_iter_conditioning:
                self.loop_map = TimestepEmbedder(config.cond_dim)
                self.loop_map.mlp[-1].weight.data.zero_()
                self.loop_map.mlp[-1].bias.data.zero_()
            if config.loop_input_injection is not None:
                self.loop_write = DiagonalWrite(config.dim, open_gate=config.loop_state_init == "noise")

    def _num_loops(self) -> int:
        if self.loop_layers is None:
            return 1
        if not self.training:
            return self.inference_loops
        return int(torch.randint(1, self.train_max_loops + 1, (), generator=self._loop_rng).item())

    def conditioning(self, sigma: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.adaLN:
            return None
        return self.sigma_map(sigma)

    def _schedule(self, n_loops: Optional[int] = None) -> tuple[list[tuple[int, Optional[int]]], int]:
        if self.loop_layers is None:
            return [(i, None) for i in range(len(self.layers))], 1
        loop_start = self.loop_layers[0]
        loop_end = self.loop_layers[-1] + 1
        if n_loops is None:
            n_loops = self._num_loops()
        self.last_num_loops = n_loops
        schedule = (
            [(i, None) for i in range(loop_start)]
            + [(i, n) for n in range(n_loops) for i in range(loop_start, loop_end)]
            + [(i, None) for i in range(loop_end, len(self.layers))]
        )
        return schedule, n_loops

    def _loop_conditioning(self, cond: Optional[torch.Tensor], n_loops: int) -> Optional[torch.Tensor]:
        if self.loop_map is None or cond is None:
            return None
        index = torch.arange(n_loops, device=cond.device, dtype=torch.float32)
        offsets = self.loop_map(index)
        shape = (n_loops,) + (1,) * (cond.ndim - 1) + (offsets.shape[-1],)
        return F.silu(cond.unsqueeze(0) + offsets.view(shape))

    def add_latent(self, hidden: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        if self.loophole_norm is None:
            raise RuntimeError("add_latent requires loophole=True")
        return hidden + self.loophole_norm(latent).to(hidden.dtype)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cond: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
        cond_index: Optional[torch.Tensor] = None,
        past_kvs: Optional[Sequence[tuple[torch.Tensor, torch.Tensor]]] = None,
        collect_kvs: bool = False,
        return_latent: bool = False,
        n_loops: Optional[int] = None,
        loop_noise: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        grad_ckpt_fn: Optional[Callable] = None,
    ):
        rotary_cos_sin = self.rotary_emb(positions, dtype=hidden.dtype)
        schedule, n_loops = self._schedule(n_loops)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, n_loops)
        write_src = hidden if self.loop_injection == "embed" else None
        all_hidden = (hidden,) if output_hidden_states else None

        def enter(h: torch.Tensor, index: int, iteration: Optional[int]):
            nonlocal write_src
            if iteration is None:
                return h, base_cond
            if self.loop_write is not None and index == self.loop_layers[0]:
                if write_src is None:
                    write_src = h
                if iteration == 0 and self.loop_state_init == "noise":
                    if loop_noise is not None:
                        h = loop_noise
                    else:
                        h = torch.randn_like(h) * (self.hidden_size ** -0.5)
                h = self.loop_write(h, write_src)
            return h, base_cond if loop_conds is None else loop_conds[iteration]

        new_kvs = [] if collect_kvs else None
        for step, (index, iteration) in enumerate(schedule):
            hidden, c = enter(hidden, index, iteration)
            block = self.layers[str(index)]
            if grad_ckpt_fn is not None and self.training and torch.is_grad_enabled() and past_kvs is None and not collect_kvs:
                hidden = grad_ckpt_fn(block, hidden, rotary_cos_sin, c, attn_mask, cond_index)
            elif past_kvs is None and not collect_kvs:
                hidden = block(hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)
            else:
                res = block(
                    hidden,
                    rotary_cos_sin,
                    c=c,
                    attn_mask=attn_mask,
                    cond_index=cond_index,
                    past_kv=None if past_kvs is None else past_kvs[step],
                    return_kv=collect_kvs,
                )
                if collect_kvs:
                    hidden, kv = res
                    new_kvs.append(kv)
                else:
                    hidden = res
            if output_hidden_states:
                all_hidden = all_hidden + (hidden,)

        out = self.norm(hidden, base_cond, cond_index)
        if not collect_kvs and not return_latent and not output_hidden_states:
            return out
        result: tuple = (out,)
        if collect_kvs:
            result += (new_kvs,)
        if return_latent:
            result += (hidden,)
        if output_hidden_states:
            result += (all_hidden,)
        return result


def _block_diff_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    causal_x0: bool = False,
    causal_xt: bool = False,
    key_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device)
    block = pos // block_size
    if causal_x0:
        x0_mask = pos[:, None] >= pos[None, :]
    else:
        x0_mask = block[:, None] >= block[None, :]
    if causal_xt:
        xt_mask = (block[:, None] == block[None, :]) & (pos[:, None] >= pos[None, :])
    else:
        xt_mask = block[:, None] == block[None, :]
    cross_mask = block[:, None] > block[None, :]

    top = torch.cat([x0_mask, torch.zeros_like(x0_mask)], dim=1)
    bot = torch.cat([cross_mask, xt_mask], dim=1)
    mask = torch.cat([top, bot], dim=0).unsqueeze(0).unsqueeze(0)  # [1, 1, 2L, 2L]

    if doc_ids is not None:
        d2 = torch.cat([doc_ids, doc_ids], dim=1)
        same_doc = d2[:, None, :, None] == d2[:, None, None, :]
        mask = mask & same_doc
    if key_valid is not None:
        kv = torch.cat([key_valid, key_valid], dim=1)[:, None, None, :].bool()
        mask = mask & kv
    return mask


def _pytorch_duo_loss(
    logits: torch.Tensor,
    xt: torch.Tensor,
    x0: torch.Tensor,
    alpha: torch.Tensor,
    dalpha: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]
    z = logits.reshape(-1, vocab_size).float()
    xt_1d = xt.expand(shape).reshape(-1).long()
    x0_1d = x0.expand(shape).reshape(-1).long()
    a = alpha.expand(shape).reshape(-1).float()
    da = dalpha.expand(shape).reshape(-1).float()
    v = valid.expand(shape).reshape(-1).bool()

    p = torch.softmax(z, dim=-1)
    oma = 1.0 - a
    va = vocab_size * a
    y = oma.unsqueeze(-1) + va.unsqueeze(-1) * p

    sum_log_y = torch.log(y.clamp_min(1e-30)).sum(dim=-1)
    y_xt = y.gather(-1, xt_1d.unsqueeze(-1)).squeeze(-1)
    y_x0 = y.gather(-1, x0_1d.unsqueeze(-1)).squeeze(-1)

    equal = (xt_1d == x0_1d).float()
    not_equal = 1.0 - equal
    xbar_xt = oma + va * equal
    coeff = da / va.clamp_min(1e-30)

    term1 = vocab_size * (1.0 / xbar_xt.clamp_min(1e-30) - 1.0 / y_xt.clamp_min(1e-30))
    const = oma / (va + oma).clamp_min(1e-30)
    term2_coef = equal * const + not_equal
    term2_offset = ((vocab_size - 1.0) * const * equal - not_equal / const.clamp_min(1e-30)) * torch.log(
        const.clamp_min(1e-30)
    )
    term2_theta = -term2_coef * (sum_log_y - vocab_size * torch.log(y_xt.clamp_min(1e-30)))
    term2_theta = term2_theta - (va / oma.clamp_min(1e-30)) * (
        torch.log(y_x0.clamp_min(1e-30)) - torch.log(y_xt.clamp_min(1e-30))
    ) * not_equal
    loss = coeff * (term1 - term2_theta - term2_offset)
    return torch.where(v, loss, torch.zeros_like(loss)).reshape(shape)


def _derive_block_seed(seed: int, prompt_ids: Sequence[int], key: int) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(int(seed).to_bytes(8, "little", signed=True))
    h.update(int(key).to_bytes(8, "little", signed=True))
    for tid in prompt_ids:
        h.update(int(tid).to_bytes(4, "little", signed=False))
    return int.from_bytes(h.digest(), "little") & ((1 << 63) - 1)


def _top_p_sample(logits: torch.Tensor, temperature: float, top_p: Optional[float]) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        pick = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(probs.shape[:-1])
        return sorted_idx.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(probs.shape[:-1])


class BasilPreTrainedModel(PreTrainedModel):
    config_class = BasilConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DDiTBlock"]
    _skip_keys_device_placement = ["past_key_values"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, EmbeddingLayer):
            nn.init.kaiming_uniform_(module.embedding, a=math.sqrt(5))
        elif isinstance(module, LayerNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, LoopholeNorm):
            module.weight.data.zero_()
        elif isinstance(module, DiagonalWrite):
            if module.open_gate:
                nn.init.xavier_uniform_(module.proj.weight)
            module.reset_gate()
        elif isinstance(module, DDiTBlock) and module.adaLN:
            module.adaLN_modulation.weight.data.zero_()
            module.adaLN_modulation.bias.data.zero_()
        elif isinstance(module, FinalNorm):
            module.norm_final.weight.data.fill_(1.0)
            if module.adaLN:
                module.adaLN_modulation.weight.data.zero_()
                module.adaLN_modulation.bias.data.zero_()


class BasilForCausalLM(BasilPreTrainedModel, GenerationMixin):
    """Hugging Face ``AutoModelForCausalLM`` / ``AutoModel`` wrapper for Basil-1B DuoDiT."""

    def __init__(self, config: BasilConfig):
        super().__init__(config)
        self.backbone = DiTBackbone(config)
        self.noise = LogLinearNoise(config.noise_eps)
        self.vocab_size = config.vocab_size
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.backbone.tok_embeddings

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.backbone.tok_embeddings = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.backbone.output

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.backbone.output = new_embeddings

    def _cond_tokens(self, sigma_value, batch: int, length: int, device: torch.device) -> Optional[torch.Tensor]:
        if not self.backbone.adaLN:
            return None
        sigma = torch.as_tensor(sigma_value, device=device, dtype=torch.float32)
        if sigma.ndim == 0:
            sigma = sigma.expand(batch).unsqueeze(1)
        elif sigma.shape == (batch,):
            sigma = sigma.unsqueeze(1)
        return self.backbone.conditioning(sigma).expand(batch, length, -1)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        t: Optional[torch.Tensor] = None,
        t_blocks: Optional[torch.Tensor] = None,
        diffusion_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        num_logits_to_keep: int = 0,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """Forward pass supporting both standard HF forward calls and DUO-ELBO training with ``labels``."""
        del use_cache, output_attentions, kwargs
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        grad_ckpt_fn = None
        if (self.gradient_checkpointing or getattr(self, "is_gradient_checkpointing", False)) and self.training and torch.is_grad_enabled():
            def grad_ckpt_fn(block, h, rot, c, m, ci):
                return self._gradient_checkpointing_func(
                    lambda _h, _c: block(_h, rot, c=_c, attn_mask=m, cond_index=ci),
                    h,
                    c,
                )

        if labels is not None:
            if input_ids is None:
                raise ValueError("Computing DUO-ELBO loss requires `input_ids` alongside `labels`.")
            batch, seq_len = input_ids.shape
            width = self.config.block_size
            n_blocks = (seq_len + width - 1) // width
            dev = input_ids.device

            if t_blocks is None:
                if t is not None:
                    t_blocks = torch.as_tensor(t, device=dev, dtype=torch.float32)
                    if t_blocks.ndim == 0:
                        t_blocks = t_blocks.expand(batch, n_blocks)
                    elif t_blocks.ndim == 1:
                        t_blocks = t_blocks[:, None].expand(batch, n_blocks)
                else:
                    t_blocks = 0.005 + 0.99 * torch.rand((batch, n_blocks), device=dev)
            if doc_ids is None:
                doc_ids = torch.zeros_like(input_ids)
            if diffusion_mask is None:
                diffusion_mask = labels != IGNORE_INDEX

            valid = (labels != IGNORE_INDEX) & diffusion_mask.bool()
            if attention_mask is not None and attention_mask.ndim == 2:
                valid = valid & attention_mask.bool()
            noised = diffusion_mask.bool()

            dalpha_blocks, alpha_blocks = self.noise(t_blocks.float())
            alpha = alpha_blocks.repeat_interleave(width, dim=1)[:, :seq_len]
            dalpha = dalpha_blocks.repeat_interleave(width, dim=1)[:, :seq_len]
            alpha = torch.where(noised, alpha, torch.ones_like(alpha))
            dalpha = torch.where(noised, dalpha, torch.zeros_like(dalpha))

            keep = torch.rand(input_ids.shape, device=dev, dtype=alpha.dtype) < alpha
            xt = torch.where(noised & ~keep, torch.randint(0, self.vocab_size, input_ids.shape, device=dev), input_ids)

            if position_ids is None:
                # Reset positions when doc_ids change.
                is_new = torch.zeros_like(doc_ids, dtype=torch.bool)
                is_new[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
                idx = torch.arange(seq_len, device=dev).unsqueeze(0).expand(batch, -1)
                doc_start = torch.cummax(torch.where(is_new, idx, 0), dim=1).values
                positions = idx - doc_start
            else:
                positions = position_ids

            hidden = self.backbone.tok_embeddings(torch.cat([input_ids, xt], dim=1))
            positions2 = torch.cat([positions, positions], dim=1)
            sigma_compact = torch.cat(
                [alpha_blocks.new_zeros((batch, 1)), -torch.log(alpha_blocks.clamp(min=1e-12))], dim=1
            )
            cond = self.backbone.conditioning(sigma_compact)
            noisy_cond_index = (torch.arange(seq_len, device=dev) // width + 1).expand(batch, -1)
            cond_index = torch.cat([torch.zeros_like(noisy_cond_index), noisy_cond_index], dim=1)
            key_valid = attention_mask.bool() if (attention_mask is not None and attention_mask.ndim == 2) else None
            attn_mask = _block_diff_mask(
                seq_len, width, dev, doc_ids=doc_ids,
                causal_x0=self.config.causal_x0, causal_xt=self.config.causal_xt, key_valid=key_valid,
            )
            n_loops = self.backbone._num_loops() if self.config.loophole else None
            if self.config.loophole:
                with torch.no_grad():
                    _, latent = self.backbone(
                        hidden, positions2, cond, attn_mask,
                        cond_index=cond_index, return_latent=True, n_loops=n_loops,
                    )
                hidden = torch.cat([hidden[:, :seq_len], self.backbone.add_latent(hidden[:, seq_len:], latent[:, seq_len:])], dim=1)

            out = self.backbone(
                hidden, positions2, cond, attn_mask,
                cond_index=cond_index, n_loops=n_loops,
                output_hidden_states=output_hidden_states, grad_ckpt_fn=grad_ckpt_fn,
            )
            if output_hidden_states:
                out_h, all_h = out
                all_h = tuple(h[:, seq_len:] for h in all_h)
            else:
                out_h, all_h = out, None

            h_noisy = out_h[:, seq_len:]
            keep_k = num_logits_to_keep or logits_to_keep
            if isinstance(keep_k, int) and keep_k > 0:
                logits = self.backbone.output(h_noisy[:, -keep_k:, :])
                loss_logits = self.backbone.output(h_noisy) if valid.any() else logits
            else:
                logits = self.backbone.output(h_noisy)
                loss_logits = logits

            terms = _pytorch_duo_loss(loss_logits, xt, input_ids, alpha, dalpha, valid)
            loss = terms.sum() / valid.sum().clamp_min(1).float()

            if not return_dict:
                res = (loss, logits)
                if all_h is not None:
                    res += (all_h,)
                return res
            return CausalLMOutputWithPast(loss=loss, logits=logits, hidden_states=all_h)

        # Standard inference / probing forward (no labels)
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Provide either `input_ids` or `inputs_embeds`.")
            hidden = self.backbone.tok_embeddings(input_ids)
            batch, seq_len = input_ids.shape
            dev = input_ids.device
        else:
            hidden = inputs_embeds
            batch, seq_len = inputs_embeds.shape[:2]
            dev = inputs_embeds.device

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(batch, -1)

        if t is None:
            sigma = torch.zeros(batch, device=dev, dtype=torch.float32)
        else:
            t_tensor = torch.as_tensor(t, device=dev, dtype=torch.float32)
            alpha = self.noise.alpha_t(t_tensor).clamp(min=1e-12)
            sigma = -torch.log(alpha)
        cond = self._cond_tokens(sigma, batch, seq_len, dev)

        attn_mask = None
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                pos = torch.arange(seq_len, device=dev)
                blk = pos // self.config.block_size
                block_causal = (blk[:, None] >= blk[None, :]).unsqueeze(0).unsqueeze(0)
                attn_mask = block_causal & attention_mask[:, None, None, :].bool()
            else:
                attn_mask = attention_mask.bool() if attention_mask.dtype != torch.bool else attention_mask

        out = self.backbone(
            hidden, position_ids, cond, attn_mask,
            past_kvs=past_key_values, output_hidden_states=output_hidden_states,
            grad_ckpt_fn=grad_ckpt_fn,
        )
        if output_hidden_states:
            out_h, all_h = out
        else:
            out_h, all_h = out, None

        keep_k = num_logits_to_keep or logits_to_keep
        if isinstance(keep_k, int) and keep_k > 0:
            out_h = out_h[:, -keep_k:, :]
        logits = self.backbone.output(out_h)

        if not return_dict:
            return (logits,) if all_h is None else (logits, all_h)
        return CausalLMOutputWithPast(logits=logits, hidden_states=all_h)

    @torch.no_grad()
    def _extend_x0_cache(self, x0_seq: torch.Tensor, upto: int, cache: X0KVCache, loops: int) -> None:
        start = cache.length
        if upto <= start:
            return
        dev = x0_seq.device
        batch = x0_seq.shape[0]
        B_sz = self.config.block_size
        rows = torch.arange(start, upto, device=dev)
        keys = torch.arange(upto, device=dev)
        if self.config.causal_x0:
            mask = rows[:, None] >= keys[None, :]
        else:
            mask = (rows[:, None] // B_sz) >= (keys[None, :] // B_sz)
        hidden = self.backbone.tok_embeddings(x0_seq[:, start:upto])
        cond = self._cond_tokens(0.0, batch, upto - start, dev)
        _, new_kvs = self.backbone(
            hidden,
            rows.unsqueeze(0).expand(batch, -1),
            cond,
            mask[None, None],
            past_kvs=cache.past(),
            collect_kvs=True,
            n_loops=loops,
        )
        cache.extend(new_kvs, upto - start)

    @torch.no_grad()
    def _block_step(
        self,
        xt_block: torch.Tensor,
        block_index: int,
        alpha_t: torch.Tensor,
        cache: X0KVCache,
        *,
        latent: Optional[torch.Tensor],
        loops: int,
        loop_noise: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length = xt_block.shape
        dev = xt_block.device
        lo = block_index * self.config.block_size
        mask = None
        if self.config.causal_xt:
            within = torch.arange(length, device=dev)
            bmask = within[:, None] >= within[None, :]
            if lo:
                bmask = torch.cat([torch.ones(length, lo, dtype=torch.bool, device=dev), bmask], dim=1)
            mask = bmask[None, None]
        sigma = -torch.log(alpha_t.clamp(min=1e-12)).reshape(())
        positions = torch.arange(lo, lo + length, device=dev).unsqueeze(0).expand(batch, -1)
        hidden = self.backbone.tok_embeddings(xt_block)
        if latent is not None and self.backbone.loophole_norm is not None:
            hidden = self.backbone.add_latent(hidden, latent)
        out_h, lat_out = self.backbone(
            hidden,
            positions,
            self._cond_tokens(sigma, batch, length, dev),
            mask,
            past_kvs=cache.past(),
            return_latent=True,
            n_loops=loops,
            loop_noise=loop_noise,
        )
        return self.backbone.output(out_h), lat_out

    @torch.no_grad()
    def diffusion_generate(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        steps_per_block: Optional[int] = None,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        pad_token_id: Optional[int] = None,
        seed: Optional[int] = None,
        loops: Optional[int] = None,
        return_dict_in_generate: bool = False,
        **kwargs,
    ) -> Union[torch.LongTensor, GenerateDecoderOnlyOutput]:
        """Generate continuations via cached block-32 uniform-state diffusion."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided.")

        was_training = self.training
        self.eval()
        try:
            dev = input_ids.device
            batch, orig_len = input_ids.shape
            B_sz = self.config.block_size
            n_steps = int(steps_per_block or B_sz)
            loops_val = int(loops or self.config.loop_inference_loops)
            pad_id = int(self.config.pad_token_id if pad_token_id is None else pad_token_id)

            if eos_token_id is None:
                stop_ids = {int(self.config.eos_token_id), 0}
            elif isinstance(eos_token_id, int):
                stop_ids = {int(eos_token_id)}
            else:
                stop_ids = {int(e) for e in eos_token_id}

            ts = torch.linspace(1.0, 0.0, B_sz + 1, device=dev)
            alphas = self.noise.alpha_t(ts)

            seq_outs: list[list[int]] = []
            max_gen = 0

            for idx in range(batch):
                row = input_ids[idx]
                if attention_mask is not None:
                    row = row[attention_mask[idx].bool()]
                prompt_list = row.tolist()

                if self.config.align_prompt_to_block:
                    pad_k = (-len(prompt_list)) % B_sz
                    aligned = [pad_id] * pad_k + prompt_list
                else:
                    aligned = list(prompt_list)

                p_len = len(aligned)
                budget = min(int(max_new_tokens), self.config.max_seq_len - p_len)
                if budget <= 0:
                    seq_outs.append([])
                    continue

                end_pos = p_len + budget
                buf_len = ((end_pos + B_sz - 1) // B_sz) * B_sz
                x0 = torch.full((1, buf_len), pad_id, dtype=torch.long, device=dev)
                x0[0, :p_len] = torch.tensor(aligned, dtype=torch.long, device=dev)

                cache = X0KVCache()
                generated: list[int] = []
                first_block = p_len // B_sz
                last_block = (end_pos - 1) // B_sz

                for b in range(first_block, last_block + 1):
                    lo, hi = b * B_sz, (b + 1) * B_sz
                    if cache.length < lo:
                        self._extend_x0_cache(x0, lo, cache, loops_val)

                    cols = torch.arange(lo, hi, device=dev)
                    valid = (cols >= p_len) & (cols < end_pos)
                    n_open = int(valid.sum().item())
                    if n_open == 0:
                        continue

                    if seed is not None:
                        b_seed = _derive_block_seed(seed + idx, aligned, b)
                        gen = torch.Generator(device=dev).manual_seed(b_seed)
                        noise_blk = torch.randint(0, self.vocab_size, (1, B_sz), device=dev, generator=gen)
                    else:
                        noise_blk = torch.randint(0, self.vocab_size, (1, B_sz), device=dev)

                    xt = torch.where(valid.unsqueeze(0), noise_blk, x0[:, lo:hi])
                    frozen = torch.zeros(B_sz, dtype=torch.bool, device=dev)
                    latent_cur = None
                    block_steps = max(1, min(n_steps, n_open))
                    committed = 0

                    for s_idx in range(block_steps):
                        rem = n_open - committed
                        rem_steps = block_steps - s_idx
                        k_commit = (rem + rem_steps - 1) // rem_steps

                        a_idx = min(int(round(committed * (B_sz - 1) / max(n_open - 1, 1))), B_sz - 1) if n_open > 1 else 0
                        alpha_t = alphas[a_idx : a_idx + 1]

                        loop_noise = None
                        if seed is not None and self.backbone.loop_state_init == "noise":
                            ns = _derive_block_seed(seed + idx, aligned, (b << 12) | committed)
                            lgen = torch.Generator(device=dev).manual_seed(ns)
                            loop_noise = torch.randn(
                                (1, B_sz, self.config.dim), device=dev, dtype=self.dtype, generator=lgen
                            ) * (self.config.dim ** -0.5)

                        logits, latent_cur = self._block_step(
                            xt, b, alpha_t, cache, latent=latent_cur, loops=loops_val, loop_noise=loop_noise
                        )
                        probs = F.softmax(logits[0].float(), dim=-1)
                        drawn = _top_p_sample(logits[0], temperature, top_p)
                        scores = probs.gather(1, drawn.unsqueeze(1)).squeeze(1)

                        open_pos = valid & ~frozen
                        scores = scores.masked_fill(~open_pos, float("-inf"))
                        k_actual = min(k_commit, int(open_pos.sum().item()))
                        picks = torch.topk(scores, k=k_actual).indices
                        xt[0, picks] = drawn[picks]
                        frozen[picks] = True
                        committed += k_actual

                    x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
                    start = max(p_len, lo) - lo
                    stop = min(end_pos, hi) - lo
                    toks = x0[0, lo + start : lo + stop].tolist()
                    stop_pos = next((j for j, tok in enumerate(toks) if tok in stop_ids), None)
                    if stop_pos is not None:
                        generated.extend(toks[: stop_pos + 1])
                        break
                    generated.extend(toks)

                seq_outs.append(generated)
                max_gen = max(max_gen, len(generated))

            out_ids = torch.full((batch, orig_len + max_gen), pad_id, dtype=torch.long, device=dev)
            out_ids[:, :orig_len] = input_ids
            for idx, gen_toks in enumerate(seq_outs):
                if gen_toks:
                    out_ids[idx, orig_len : orig_len + len(gen_toks)] = torch.tensor(
                        gen_toks, dtype=torch.long, device=dev
                    )

            if return_dict_in_generate:
                return GenerateDecoderOnlyOutput(sequences=out_ids)
            return out_ids
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config=None,
        **kwargs,
    ) -> Union[torch.LongTensor, GenerateDecoderOnlyOutput]:
        """Standard HF ``model.generate(...)`` entry point backed by block-32 uniform diffusion."""
        input_ids = kwargs.pop("input_ids", inputs)
        if generation_config is not None:
            kwargs.setdefault("max_new_tokens", getattr(generation_config, "max_new_tokens", 256) or 256)
            kwargs.setdefault("temperature", getattr(generation_config, "temperature", 0.0) or 0.0)
            kwargs.setdefault("top_p", getattr(generation_config, "top_p", None))
            kwargs.setdefault("eos_token_id", getattr(generation_config, "eos_token_id", None))
            kwargs.setdefault("pad_token_id", getattr(generation_config, "pad_token_id", None))
        return self.diffusion_generate(input_ids=input_ids, **kwargs)


__all__ = ["BasilConfig", "BasilPreTrainedModel", "BasilForCausalLM"]
