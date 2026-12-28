"""Minimal Triton + CUDA-Graph fast block-diffusion engine for Basil-1B.

Systems optimizations:
  1. Compact (B, D) adaLN conditioning across all 29 looped layer steps.
  2. Static pre-allocated KV cache + Split-K Shared-Prefix Triton FlashDecoding
     (single CUDA graph per bucket handles every sequence length 0..max_seq).
  3. Fused Split-V 1-pass Triton Online-Softmax + Top-1 + Argmax + Shannon Entropy.
  4. torch.compile(mode="default") inside explicit torch.cuda.CUDAGraphs.
  5. Optional Hopper Static Per-Tensor FP8 (float8_e4m3fn, BF16 lm_head).
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
import triton
import triton.language as tl

from .model import BasilInference


def derive_block_seed(seed: int, prompt_ids: list[int] | tuple[int, ...], block_idx: int) -> int:
    """Deterministic 63-bit seed from (seed, prompt_ids, block_idx), independent of batch/shard order."""
    h = hashlib.blake2b(digest_size=8)
    h.update(int(seed).to_bytes(8, "little", signed=True))
    h.update(int(block_idx).to_bytes(8, "little", signed=True))
    for tid in prompt_ids:
        h.update(int(tid).to_bytes(4, "little", signed=False))
    return int.from_bytes(h.digest(), "little") & ((1 << 63) - 1)


def fresh_noise(
    inf: BasilInference,
    shape: tuple[int, ...],
    *,
    seed: int | None = None,
    prompt_ids: list[int] | tuple[int, ...] | None = None,
    block_idx: int | None = None,
) -> torch.Tensor:
    """Uniform random token draws for an uninitialized 32-token diffusion block.

    When `seed` and `prompt_ids` are provided, draws from a private generator
    seeded deterministically by `(seed, prompt_ids, block_idx)` so initial block
    noise is independent of batch composition and GPU sharding.
    """
    if seed is not None and prompt_ids is not None:
        b_seed = derive_block_seed(seed, prompt_ids, 0 if block_idx is None else block_idx)
        gen = torch.Generator(device=inf.device)
        gen.manual_seed(b_seed)
        return torch.randint(0, inf.vocab_size, shape, device=inf.device, generator=gen)
    return torch.randint(0, inf.vocab_size, shape, device=inf.device)


def build_kv_slot_schedule(
    schedule: list[tuple[int, int | None]],
    n_layers: int,
    n_loops: int,
    kv_last_loop: bool,
) -> tuple[int, list[tuple[int, bool]]]:
    """Map each schedule step `(layer_idx, iteration)` to `(kv_cache_slot, write_on_commit)`.

    - `kv_last_loop=False`: full per-visit cache (`n_kv_slots = len(schedule) = 29`);
      every schedule step reads and writes its own dedicated slot.
    - `kv_last_loop=True`: last-loop-only cache (`n_kv_slots = n_layers = 14`);
      every core iteration attends to slot `layer_idx` (holding the last core iteration's K/V
      for earlier committed blocks) plus its own `k_cur, v_cur` inside the current block,
      and only prelude/coda (`iteration is None`) and the last core loop
      (`iteration == n_loops - 1`) write to the cache on commit/prefill.
    """
    if not kv_last_loop:
        return len(schedule), [(step, True) for step in range(len(schedule))]
    mapping = [
        (int(layer_idx), (iteration is None) or (iteration == n_loops - 1))
        for layer_idx, iteration in schedule
    ]
    return int(n_layers), mapping


# ============================================================================
# 1. Fused Split-V 1-Pass Triton Online-Softmax + Top1 + Argmax + Entropy
# ============================================================================

@triton.jit
def _top1_ent_stage1_kernel(
    logits_ptr,
    part_m_ptr,
    part_l_ptr,
    part_s_ptr,
    part_idx_ptr,
    stride_row,
    V: tl.constexpr,
    CHUNK_V: tl.constexpr,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    start_v = sp * CHUNK_V
    end_v = tl.minimum(start_v + CHUNK_V, V)
    row_base = logits_ptr + row.to(tl.int64) * stride_row

    m_i = -1e30
    l_i = 0.0
    s_i = 0.0
    idx_i = V + 1

    offs = tl.arange(0, BLOCK_V)
    col = start_v
    while col < end_v:
        c = col + offs
        mask = c < end_v
        x = tl.load(row_base + c, mask=mask, other=-1e30).to(tl.float32)
        tile_m = tl.max(x, axis=0)
        is_max = (x == tile_m) & mask
        tile_idx = tl.min(tl.where(is_max, c, V + 1), axis=0)

        better = tile_m > m_i
        tied = (tile_m == m_i) & (tile_idx < idx_i)
        idx_i = tl.where(better | tied, tile_idx, idx_i)

        m_new = tl.maximum(m_i, tile_m)
        alpha = tl.exp(m_i - m_new)
        e = tl.where(mask, tl.exp(x - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(e, axis=0)
        s_i = s_i * alpha + tl.sum(x * e, axis=0)
        m_i = m_new
        col += BLOCK_V

    out_off = row * SPLIT_V + sp
    tl.store(part_m_ptr + out_off, m_i)
    tl.store(part_l_ptr + out_off, l_i)
    tl.store(part_s_ptr + out_off, s_i)
    tl.store(part_idx_ptr + out_off, idx_i)


@triton.jit
def _top1_ent_stage2_kernel(
    part_m_ptr,
    part_l_ptr,
    part_s_ptr,
    part_idx_ptr,
    out_drawn_ptr,
    out_score_ptr,
    out_ent_ptr,
    V: tl.constexpr,
    SPLIT_V: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, SPLIT_V)
    base = row * SPLIT_V + offs
    ms = tl.load(part_m_ptr + base)
    ls = tl.load(part_l_ptr + base)
    ss = tl.load(part_s_ptr + base)
    idxs = tl.load(part_idx_ptr + base)

    m_glob = tl.max(ms, axis=0)
    is_best = ms == m_glob
    idx_glob = tl.min(tl.where(is_best, idxs, V + 1), axis=0)
    idx_glob = tl.where(idx_glob < V, idx_glob, 0)

    w = tl.exp(ms - m_glob)
    l_glob = tl.sum(ls * w, axis=0)
    s_glob = tl.sum(ss * w, axis=0)

    score = 1.0 / tl.maximum(l_glob, 1e-12)
    ent = m_glob + tl.log(tl.maximum(l_glob, 1e-12)) - (s_glob / tl.maximum(l_glob, 1e-12))
    ent = tl.maximum(ent, 0.0)

    tl.store(out_drawn_ptr + row, idx_glob.to(tl.int64))
    tl.store(out_score_ptr + row, score)
    tl.store(out_ent_ptr + row, ent)


@torch.library.custom_op("basil_infer::top1_ent", mutates_args=("part_m", "part_l", "part_s", "part_idx"))
def _op_top1_ent(
    logits_3d: torch.Tensor,
    part_m: torch.Tensor,
    part_l: torch.Tensor,
    part_s: torch.Tensor,
    part_idx: torch.Tensor,
    split_v: int,
    chunk_v: int,
    block_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, V = logits_3d.shape
    N = B * S
    flat = logits_3d.reshape(N, V)
    drawn = torch.empty(N, dtype=torch.int64, device=flat.device)
    score = torch.empty(N, dtype=torch.float32, device=flat.device)
    ent = torch.empty(N, dtype=torch.float32, device=flat.device)
    _top1_ent_stage1_kernel[(N, split_v)](
        flat, part_m, part_l, part_s, part_idx, flat.stride(0),
        V=V, CHUNK_V=chunk_v, SPLIT_V=split_v, BLOCK_V=block_v, num_warps=8,
    )
    _top1_ent_stage2_kernel[(N,)](
        part_m, part_l, part_s, part_idx, drawn, score, ent,
        V=V, SPLIT_V=split_v, num_warps=1,
    )
    return drawn.view(B, S), score.view(B, S), ent.view(B, S)


@_op_top1_ent.register_fake
def _op_top1_ent_fake(logits_3d, part_m, part_l, part_s, part_idx, split_v, chunk_v, block_v):
    B, S, _ = logits_3d.shape
    return (
        torch.empty((B, S), dtype=torch.int64, device=logits_3d.device),
        torch.empty((B, S), dtype=torch.float32, device=logits_3d.device),
        torch.empty((B, S), dtype=torch.float32, device=logits_3d.device),
    )


class _Top1EntropyWorkspace:
    def __init__(self, max_rows: int, vocab_size: int, device: torch.device, split_v: int = 8):
        self.split_v = split_v
        self.vocab_size = vocab_size
        self.block_v = 1024
        self.chunk_v = triton.cdiv(triton.cdiv(vocab_size, split_v), self.block_v) * self.block_v
        self.part_m = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)
        self.part_l = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)
        self.part_s = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)
        self.part_idx = torch.empty((max_rows, split_v), dtype=torch.int32, device=device)

    def run(self, logits_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _op_top1_ent(
            logits_3d, self.part_m, self.part_l, self.part_s, self.part_idx,
            self.split_v, self.chunk_v, self.block_v,
        )


# ============================================================================
# 2. Split-K Shared-Prefix Static-KV FlashDecoding + In-Place KV32 Writer
# ============================================================================

@triton.jit
def _write_kv32_kernel(
    k_cur_ptr,
    v_cur_ptr,
    k_cache_ptr,
    v_cache_ptr,
    kv_len_ptr,
    sk_h, sk_m, sk_d,
    sv_h, sv_m, sv_d,
    stride_ch, stride_cn, stride_cd,
    BLOCK_CUR: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    h = tl.program_id(0)
    lo = tl.load(kv_len_ptr)
    offs_m = tl.arange(0, BLOCK_CUR)
    offs_d = tl.arange(0, HEAD_DIM)
    k_src = h * sk_h + offs_m[:, None] * sk_m + offs_d[None, :] * sk_d
    v_src = h * sv_h + offs_m[:, None] * sv_m + offs_d[None, :] * sv_d
    dst_off = h * stride_ch + (lo + offs_m[:, None]) * stride_cn + offs_d[None, :] * stride_cd
    tl.store(k_cache_ptr + dst_off, tl.load(k_cur_ptr + k_src))
    tl.store(v_cache_ptr + dst_off, tl.load(v_cur_ptr + v_src))


@triton.jit
def _splitk_shared_attn_stage1(
    q_ptr, k_cur_ptr, v_cur_ptr, k_cache_ptr, v_cache_ptr,
    part_o_ptr, part_m_ptr, part_l_ptr,
    kv_len_ptr,
    sq_b, sq_h, sq_m, sq_d,
    sk_b, sk_h, sk_m, sk_d,
    sv_b, sv_h, sv_m, sv_d,
    stride_ch, stride_cn, stride_cd,
    B_TOTAL: tl.constexpr,
    B_GROUP: tl.constexpr,
    H: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    """Processes B_GROUP branches (up to 4 -> M<=128) per CTA, reading shared prefix KV ONCE."""
    hg = tl.program_id(0)
    sp = tl.program_id(1)
    n_groups = tl.cdiv(B_TOTAL, B_GROUP)
    h = hg // n_groups
    g = hg % n_groups
    b_base = g * B_GROUP

    kv_len = tl.load(kv_len_ptr)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_bm = tl.arange(0, B_GROUP * 32)
    b_rel = offs_bm // 32
    b_abs = b_base + b_rel
    m_idx = offs_bm % 32
    valid_b = b_abs < B_TOTAL

    q = tl.load(
        q_ptr + b_abs[:, None] * sq_b + h * sq_h + m_idx[:, None] * sq_m + offs_d[None, :] * sq_d,
        mask=valid_b[:, None], other=0.0,
    )
    qk_scale = SM_SCALE * 1.4426950408889634
    m_i = tl.full([B_GROUP * 32], -1e30, dtype=tl.float32)
    l_i = tl.zeros([B_GROUP * 32], dtype=tl.float32)
    acc = tl.zeros([B_GROUP * 32, HEAD_DIM], dtype=tl.float32)

    n_tiles = tl.cdiv(kv_len, BLOCK_N)
    tiles_per_sp = tl.maximum(tl.cdiv(n_tiles, SPLIT_K), 1)
    t_lo = tl.minimum(sp * tiles_per_sp, n_tiles)
    t_hi = tl.minimum(t_lo + tiles_per_sp, n_tiles)

    k_c_base = k_cache_ptr + h * stride_ch
    v_c_base = v_cache_ptr + h * stride_ch
    offs_n_base = tl.arange(0, BLOCK_N)
    t = t_lo
    while t < t_hi:
        offs_n = t * BLOCK_N + offs_n_base
        mask_n = offs_n < kv_len
        k_tile = tl.load(
            k_c_base + offs_n[:, None] * stride_cn + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None], other=0.0,
        )
        qk = tl.dot(q, tl.trans(k_tile)) * qk_scale
        qk = tl.where(mask_n[None, :], qk, -1e30)
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_tile = tl.load(
            v_c_base + offs_n[:, None] * stride_cn + offs_d[None, :] * stride_cd,
            mask=mask_n[:, None], other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
        m_i = m_new
        t += 1

    # Split 0 handles branch-local 32-token bidirectional self-attention
    if sp == 0:
        k_loc = tl.load(
            k_cur_ptr + b_abs[:, None] * sk_b + h * sk_h + m_idx[:, None] * sk_m + offs_d[None, :] * sk_d,
            mask=valid_b[:, None], other=0.0,
        )
        v_loc = tl.load(
            v_cur_ptr + b_abs[:, None] * sv_b + h * sv_h + m_idx[:, None] * sv_m + offs_d[None, :] * sv_d,
            mask=valid_b[:, None], other=0.0,
        )
        qk_loc = tl.dot(q, tl.trans(k_loc)) * qk_scale
        same_b = (b_rel[:, None] == b_rel[None, :]) & valid_b[None, :]
        qk_loc = tl.where(same_b, qk_loc, -1e30)
        m_ij = tl.max(qk_loc, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk_loc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_loc)
        m_i = m_new

    bm_glob = b_abs * 32 + m_idx
    base_ml = (h * SPLIT_K + sp) * (B_TOTAL * 32) + bm_glob
    tl.store(part_m_ptr + base_ml, m_i, mask=valid_b)
    tl.store(part_l_ptr + base_ml, l_i, mask=valid_b)
    tl.store(part_o_ptr + base_ml[:, None] * HEAD_DIM + offs_d[None, :], acc, mask=valid_b[:, None])


@triton.jit
def _splitk_shared_attn_stage2(
    part_o_ptr, part_m_ptr, part_l_ptr, out_ptr,
    so_b, so_h, so_m, so_d,
    B_TOTAL: tl.constexpr, SPLIT_K: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    h = tl.program_id(0)
    bm = tl.program_id(1)
    b = bm // 32
    m = bm % 32
    offs_s = tl.arange(0, SPLIT_K)
    offs_d = tl.arange(0, HEAD_DIM)
    idx_s = (h * SPLIT_K + offs_s) * (B_TOTAL * 32) + bm
    ms = tl.load(part_m_ptr + idx_s)
    ls = tl.load(part_l_ptr + idx_s)
    m_glob = tl.max(ms, axis=0)
    w = tl.where(ls > 0.0, tl.math.exp2(ms - m_glob), 0.0)
    l_glob = tl.sum(ls * w, axis=0)
    os_tile = tl.load(part_o_ptr + idx_s[:, None] * HEAD_DIM + offs_d[None, :])
    acc = tl.sum(tl.where((ls > 0.0)[:, None], os_tile * w[:, None], 0.0), axis=0)
    out = (acc / tl.maximum(l_glob, 1e-12)).to(tl.bfloat16)
    tl.store(out_ptr + b * so_b + h * so_h + m * so_m + offs_d * so_d, out)


@torch.library.custom_op(
    "basil_infer::splitk_static_kv_attn",
    mutates_args=("k_cache", "v_cache", "part_o", "part_m", "part_l"),
)
def triton_splitk_attn(
    q: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_len_gpu: torch.Tensor,
    part_o: torch.Tensor,
    part_m: torch.Tensor,
    part_l: torch.Tensor,
    write_to_cache: bool = False,
) -> torch.Tensor:
    B, H, S, D = q.shape
    if write_to_cache:
        _write_kv32_kernel[(H,)](
            k_cur, v_cur, k_cache, v_cache, kv_len_gpu,
            k_cur.stride(1), k_cur.stride(2), k_cur.stride(3),
            v_cur.stride(1), v_cur.stride(2), v_cur.stride(3),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            BLOCK_CUR=32, HEAD_DIM=64, num_warps=4,
        )
    out = torch.empty((B, H, S, D), dtype=q.dtype, device=q.device)
    if B == 1:
        b_group, n_groups = 1, 1
    elif B == 2:
        b_group, n_groups = 2, 1
    elif B <= 4:
        b_group, n_groups = 4, 1
    else:
        b_group, n_groups = 4, (B + 3) // 4
    split_k = 4
    _splitk_shared_attn_stage1[(H * n_groups, split_k)](
        q, k_cur, v_cur, k_cache, v_cache,
        part_o, part_m, part_l, kv_len_gpu,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k_cur.stride(0), k_cur.stride(1), k_cur.stride(2), k_cur.stride(3),
        v_cur.stride(0), v_cur.stride(1), v_cur.stride(2), v_cur.stride(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        B_TOTAL=B, B_GROUP=b_group, H=H, SPLIT_K=split_k,
        BLOCK_N=64, HEAD_DIM=64, SM_SCALE=D ** -0.5,
        num_warps=4, num_stages=3,
    )
    _splitk_shared_attn_stage2[(H, B * 32)](
        part_o, part_m, part_l, out,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        B_TOTAL=B, SPLIT_K=split_k, HEAD_DIM=64, num_warps=1,
    )
    return out


@triton_splitk_attn.register_fake
def _triton_splitk_attn_fake(q, k_cur, v_cur, k_cache, v_cache, kv_len_gpu, part_o, part_m, part_l, write_to_cache=False):
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


# ============================================================================
# 3. Optional Hopper Static Per-Tensor FP8 Linear (BF16 lm_head kept intact)
# ============================================================================

class StaticFP8Linear(nn.Module):
    """Per-tensor weight + calibrated static activation FP8 via torch._scaled_mm (Hopper SM90+)."""

    def __init__(self, lin: nn.Linear, act_amax: float):
        super().__init__()
        w = lin.weight.detach().float()
        N, K = w.shape
        assert K % 16 == 0 and N % 16 == 0
        w_scale = max(float(w.abs().max()) / 448.0, 1e-12)
        w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        a_scale = max(float(act_amax) / 448.0, 1e-12)
        self.register_buffer("w_fp8_row", w_fp8)
        self.register_buffer("scale_a", torch.tensor([a_scale], dtype=torch.float32, device=w.device))
        self.register_buffer("inv_scale_a", torch.tensor([1.0 / a_scale], dtype=torch.bfloat16, device=w.device))
        self.register_buffer("scale_b", torch.tensor([w_scale], dtype=torch.float32, device=w.device))
        if lin.bias is not None:
            self.register_buffer("bias_bf16", lin.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_bf16 = None
        self.in_features = K
        self.out_features = N

    def _apply(self, fn):
        """Preserve FP8 weight & FP32 scale dtypes if parent model calls `.to(dtype)`."""
        for name, buf in list(self._buffers.items()):
            if buf is None:
                continue
            orig_dtype = buf.dtype
            new_buf = fn(buf)
            if new_buf.dtype != orig_dtype:
                new_buf = new_buf.to(dtype=orig_dtype)
            self._buffers[name] = new_buf
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        x_fp8 = (x2d * self.inv_scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.w_fp8_row.t(),
            scale_a=self.scale_a,
            scale_b=self.scale_b,
            bias=self.bias_bf16,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.view(*orig_shape, self.out_features)


@torch.no_grad()
def calibrate_and_apply_static_fp8(inf: BasilInference, *, include_lm_head: bool = False) -> int:
    """Calibrate per-layer activation amax on representative prompts across all 4 loops + sigmas."""
    bb = inf.model.backbone
    if any(isinstance(m, StaticFP8Linear) for m in bb.modules()):
        return 0
    targets: dict[str, nn.Linear] = {}
    for idx in range(len(bb.layers)):
        blk = bb.layers[str(idx)]
        targets[f"L{idx}.attn_qkv"] = blk.attn_qkv
        targets[f"L{idx}.attn_out"] = blk.attn_out
        targets[f"L{idx}.mlp0"] = blk.mlp[0]
        targets[f"L{idx}.mlp2"] = blk.mlp[2]
    if include_lm_head and isinstance(inf.model.output, nn.Linear):
        targets["lm_head"] = inf.model.output

    amaxes = {k: 1e-4 for k in targets}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod, inp):
            v = float(inp[0].detach().abs().max())
            if v > amaxes[name]:
                amaxes[name] = v
        return _hook

    for name, mod in targets.items():
        hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    cal_texts = [
        "Solve for x: 3x^2 - 7x + 2 = 0. Show your steps.",
        "Write a Python function to compute the longest increasing subsequence of a list of integers.",
        "A store sells apples for $2 and oranges for $3. If Alice buys 7 fruits for $17, how many apples did she buy?",
        "Prove that the sum of the first n odd positive integers equals n^2.",
    ]
    device = inf.device
    for txt in cal_texts:
        p = inf.build_prompt(txt, 256, think=True)
        L = min(len(p), 256)
        x_clean = torch.tensor(p[:L], dtype=torch.long, device=device).unsqueeze(0)
        pos = torch.arange(L, device=device).unsqueeze(0)
        h = bb.tok_embeddings(x_clean)
        c0 = bb.conditioning(torch.zeros((1, 1), dtype=torch.bfloat16, device=device)).squeeze(1)
        out_c, lat_c = bb(h, pos, c0, None, return_latent=True)
        _ = inf.logits(out_c)
        xt = fresh_noise(inf, (1, 32))
        pos32 = torch.arange(L, L + 32, device=device).unsqueeze(0)
        for sig_val in (0.05, 0.5, 2.0, 5.0):
            h_n = bb.tok_embeddings(xt) + bb.loophole_norm(lat_c[:, -32:, :]).to(h.dtype)
            cn = bb.conditioning(torch.full((1, 1), sig_val, dtype=torch.bfloat16, device=device)).squeeze(1)
            out_n = bb(h_n, pos32, cn, None, return_latent=False)
            _ = inf.logits(out_n)

    for hk in hooks:
        hk.remove()

    n_rep = 0
    for idx in range(len(bb.layers)):
        blk = bb.layers[str(idx)]
        blk.attn_qkv = StaticFP8Linear(blk.attn_qkv, amaxes[f"L{idx}.attn_qkv"] * 1.05)
        blk.attn_out = StaticFP8Linear(blk.attn_out, amaxes[f"L{idx}.attn_out"] * 1.05)
        blk.mlp[0] = StaticFP8Linear(blk.mlp[0], amaxes[f"L{idx}.mlp0"] * 1.05)
        blk.mlp[2] = StaticFP8Linear(blk.mlp[2], amaxes[f"L{idx}.mlp2"] * 1.05)
        n_rep += 4
    if include_lm_head and "lm_head" in amaxes:
        inf.model.output = StaticFP8Linear(inf.model.output, amaxes["lm_head"] * 1.05)
        n_rep += 1
    return n_rep


# ============================================================================
# 4. SigmaFastBlockEngine (CUDA-Graphed + torch.compile Triton Block Engine)
# ============================================================================

class SigmaFastBlockEngine:
    """Ultra-fast bs=1 CUDA-graphed Triton block-diffusion engine for Basil-1B."""

    def __init__(
        self,
        inf: BasilInference,
        *,
        max_seq: int = 4864,
        buckets: tuple[int, ...] = (1, 4, 8, 12),
        precision: str = "bf16",
        use_compile: bool = True,
        kv_last_loop: bool = False,
    ):
        if precision not in ("bf16", "fp8", "fp8_static"):
            raise ValueError(f"Unsupported precision={precision!r}; choose 'bf16' or 'fp8'")
        self.inf = inf
        self.bb = inf.model.backbone
        self.device = torch.device(inf.device)
        self.B_sz = inf.block_size
        self.max_seq = int(max_seq)
        self.buckets = tuple(sorted(buckets))
        self.precision = "fp8_static" if precision == "fp8" else precision
        self.kv_last_loop = bool(kv_last_loop)

        if not any(isinstance(m, StaticFP8Linear) for m in self.bb.modules()):
            inf.model.to(torch.bfloat16)
        if hasattr(self.bb, "rotary_emb") and hasattr(self.bb.rotary_emb, "inv_freq"):
            self.bb.rotary_emb.inv_freq.data = self.bb.rotary_emb.inv_freq.data.float()

        self.n_fp8_layers = 0
        if self.precision == "fp8_static":
            cap = torch.cuda.get_device_capability(self.device)
            if cap[0] < 9:
                raise RuntimeError(f"FP8 requires Hopper/Blackwell SM90+ GPU, got SM{cap[0]}{cap[1]}; use precision='bf16'.")
            self.n_fp8_layers = calibrate_and_apply_static_fp8(inf, include_lm_head=False)

        schedule, n_loops = self.bb._schedule(None)
        self.n_steps = len(schedule)
        self.n_layers = len(self.bb.layers)
        self.n_kv_slots, self._kv_slot_map = build_kv_slot_schedule(
            schedule, self.n_layers, n_loops, self.kv_last_loop
        )
        first_layer = next(iter(self.bb.layers.values()))
        self.n_heads = first_layer.n_heads
        self.hidden_size = self.bb.hidden_size
        self.head_dim = self.hidden_size // self.n_heads
        self.vocab_size = inf.model.output.out_features if hasattr(inf.model.output, "out_features") else inf.vocab_size
        max_b = max(self.buckets)
        self.cache_len = 0

        self.k_cache = torch.zeros(
            (self.n_kv_slots, self.n_heads, self.max_seq, self.head_dim),
            dtype=torch.bfloat16, device=self.device,
        )
        self.v_cache = torch.zeros(
            (self.n_kv_slots, self.n_heads, self.max_seq, self.head_dim),
            dtype=torch.bfloat16, device=self.device,
        )
        self.kv_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.part_o = torch.empty((self.n_heads, 4, max_b * self.B_sz, self.head_dim), dtype=torch.float32, device=self.device)
        self.part_m = torch.empty((self.n_heads, 4, max_b * self.B_sz), dtype=torch.float32, device=self.device)
        self.part_l = torch.empty((self.n_heads, 4, max_b * self.B_sz), dtype=torch.float32, device=self.device)
        self.top1_ws = _Top1EntropyWorkspace(max_b * self.B_sz, self.vocab_size, self.device, split_v=8)

        self._kv_stores_read = [
            (lambda q, k, v, s=slot: triton_splitk_attn(
                q, k, v, self.k_cache[s], self.v_cache[s], self.kv_len_gpu,
                self.part_o, self.part_m, self.part_l, False,
            ))
            for slot, _ in self._kv_slot_map
        ]
        self._kv_stores_write = [
            (lambda q, k, v, s=slot, w=can_write: triton_splitk_attn(
                q, k, v, self.k_cache[s], self.v_cache[s], self.kv_len_gpu,
                self.part_o, self.part_m, self.part_l, w,
            ))
            for slot, can_write in self._kv_slot_map
        ]

        self._use_compile = use_compile
        self._extend_fn = torch.compile(self._extend_step_raw, mode="default", dynamic=False) if use_compile else self._extend_step_raw
        self.extend_graph = self._capture_extend32()
        self.graphs: dict[int, dict] = {b: self._capture_bucket(b) for b in self.buckets}

    @property
    def kv_cache_nbytes(self) -> int:
        return int(self.k_cache.nbytes + self.v_cache.nbytes)

    def reset_cache(self) -> None:
        self.cache_len = 0
        self.kv_len_gpu.zero_()

    def _extend_step_raw(self, xt, pos, sig, z0):
        h = self.bb.tok_embeddings(xt)
        c = self.bb.conditioning(sig).squeeze(1)
        return self.bb(
            h, pos, c, None, cond_index=None, kv_stores=self._kv_stores_write,
            return_latent=False, loop_noise=z0,
        )

    def _make_denoise_fn(self):
        def _fn(xt, pos, sig, lat, lat_flag, z0):
            h = self.bb.tok_embeddings(xt)
            if self.inf.loophole:
                h = h + lat_flag * self.bb.loophole_norm(lat).to(h.dtype)
            c = self.bb.conditioning(sig).squeeze(1)
            out, lat_out = self.bb(
                h, pos, c, None, cond_index=None, kv_stores=self._kv_stores_read,
                return_latent=True, loop_noise=z0,
            )
            logits = self.inf.logits(out)
            drawn, scores, ent = self.top1_ws.run(logits)
            return drawn, scores, ent, lat_out

        return torch.compile(_fn, mode="default", dynamic=False) if self._use_compile else _fn

    def _capture_extend32(self) -> dict:
        s_xt = torch.zeros((1, self.B_sz), dtype=torch.long, device=self.device)
        s_pos = torch.arange(self.B_sz, dtype=torch.long, device=self.device).unsqueeze(0)
        s_sig = torch.zeros((1, 1), dtype=torch.bfloat16, device=self.device)
        s_z0 = torch.zeros((1, self.B_sz, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.kv_len_gpu.fill_(64)
        with torch.no_grad():
            for _ in range(3):
                self._extend_fn(s_xt, s_pos, s_sig, s_z0)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                self._extend_fn(s_xt, s_pos, s_sig, s_z0)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            o_ext = self._extend_fn(s_xt, s_pos, s_sig, s_z0)
        self.kv_len_gpu.zero_()
        return {"graph": g, "xt": s_xt, "pos": s_pos, "sig": s_sig, "z0": s_z0, "out": o_ext}

    def _capture_bucket(self, B_pad: int) -> dict:
        s_xt = torch.zeros((B_pad, self.B_sz), dtype=torch.long, device=self.device)
        s_pos = torch.arange(self.B_sz, dtype=torch.long, device=self.device).unsqueeze(0).expand(B_pad, -1).contiguous()
        s_sig = torch.ones((B_pad, 1), dtype=torch.bfloat16, device=self.device)
        s_lat = torch.zeros((B_pad, self.B_sz, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        s_lf = torch.zeros((1, 1, 1), dtype=torch.bfloat16, device=self.device)
        s_z0 = torch.zeros((B_pad, self.B_sz, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.kv_len_gpu.fill_(64)

        denoise_fn = self._make_denoise_fn()
        with torch.no_grad():
            for _ in range(3):
                denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf, s_z0)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf, s_z0)
        torch.cuda.current_stream(self.device).wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            o_drawn, o_scores, o_ent, o_lat = denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf, s_z0)
        self.kv_len_gpu.zero_()
        return {
            "graph": g, "fn": denoise_fn,
            "xt": s_xt, "pos": s_pos, "sig": s_sig, "lat": s_lat, "lf": s_lf, "z0": s_z0,
            "drawn": o_drawn, "scores": o_scores, "ent": o_ent, "lat_out": o_lat,
        }

    def _fill_loop_noise(self, buf: torch.Tensor, noise_seed: int | None) -> None:
        std = self.hidden_size ** -0.5
        if noise_seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(noise_seed)
            buf.normal_(0.0, std, generator=gen)
        else:
            buf.normal_(0.0, std)

    @torch.no_grad()
    def extend_cache(
        self,
        x0: torch.Tensor,
        target_len: int,
        *,
        seed: int | None = None,
        prompt_ids: list[int] | tuple[int, ...] | None = None,
    ) -> int:
        lo = self.cache_len
        if target_len <= lo:
            return 0
        n_fwd = 0
        pos_cur = lo
        eg = self.extend_graph
        while pos_cur + self.B_sz <= target_len:
            eg["xt"].copy_(x0[:, pos_cur : pos_cur + self.B_sz])
            eg["pos"].copy_(torch.arange(pos_cur, pos_cur + self.B_sz, device=self.device).unsqueeze(0))
            self.kv_len_gpu.fill_(pos_cur)
            ns = derive_block_seed(seed, prompt_ids, (pos_cur // self.B_sz) ^ 0x3C3C3C3C) if (seed is not None and prompt_ids is not None) else None
            self._fill_loop_noise(eg["z0"], ns)
            eg["graph"].replay()
            pos_cur += self.B_sz
            n_fwd += 1
        self.cache_len = pos_cur
        self.kv_len_gpu.fill_(pos_cur)
        return n_fwd

    @torch.no_grad()
    def forward_block(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        latent_1: torch.Tensor | None,
        *,
        noise_seed: int | None = None,
    ):
        B_tree = xt_batch.shape[0]
        B_pad = next(b for b in self.buckets if b >= B_tree)
        g = self.graphs[B_pad]
        lo = block_index * self.B_sz

        g["xt"][:B_tree].copy_(xt_batch)
        if B_tree < B_pad:
            g["xt"][B_tree:].copy_(xt_batch[-1:])
        g["pos"].copy_(torch.arange(lo, lo + self.B_sz, device=self.device).unsqueeze(0))
        sig_v = (-torch.log(alpha_batch.clamp(min=1e-12))).reshape(B_tree, 1).to(torch.bfloat16)
        g["sig"][:B_tree].copy_(sig_v)
        if B_tree < B_pad:
            g["sig"][B_tree:].copy_(sig_v[-1:])
        if latent_1 is not None and self.inf.loophole:
            g["lat"].copy_(latent_1)
            g["lf"].fill_(1.0)
        else:
            g["lf"].zero_()
        self._fill_loop_noise(g["z0"], noise_seed)

        g["graph"].replay()
        return g["drawn"][:B_tree], g["scores"][:B_tree], g["ent"][:B_tree], g["lat_out"][:B_tree]

    @torch.no_grad()
    def forward_block_logits(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        latent_1: torch.Tensor | None,
        *,
        noise_seed: int | None = None,
    ) -> torch.Tensor:
        """Return raw `(B, block_size, vocab_size)` logits using the engine's exact KV cache & attention path."""
        B_tree = xt_batch.shape[0]
        lo = block_index * self.B_sz
        pos = torch.arange(lo, lo + self.B_sz, device=self.device).unsqueeze(0).expand(B_tree, -1).contiguous()
        sig = (-torch.log(alpha_batch.clamp(min=1e-12))).reshape(B_tree, 1).to(torch.bfloat16)
        z0 = torch.empty((B_tree, self.B_sz, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self._fill_loop_noise(z0, noise_seed)
        h = self.bb.tok_embeddings(xt_batch)
        if latent_1 is not None and self.inf.loophole:
            h = h + self.bb.loophole_norm(latent_1.to(h.dtype)).to(h.dtype)
        c = self.bb.conditioning(sig).squeeze(1)
        out = self.bb(
            h, pos, c, None, cond_index=None, kv_stores=self._kv_stores_read,
            return_latent=False, loop_noise=z0,
        )
        return self.inf.logits(out)
