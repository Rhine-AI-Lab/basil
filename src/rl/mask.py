# Derived from FLARE (https://github.com/yuchen-zhu-zyc/FLARE),
# `torchtitan/models/qwen3_5/model/dllm_model.py`. Licensed under the FLARE
# Non-Commercial License; see LICENSE and NOTICE.
"""Block-diffusion attention mask over a packed `[x0; xt]` row.

Ported from FLARE (`torchtitan/models/qwen3_5/model/dllm_model.py`). The layout
is clean-first: positions `[0, L)` are the clean stream `x0`, positions
`[L, 2L)` are the noised stream `xt`. Three visibility components, plus the
document conjunct that makes packing safe:

  x0 -> x0     block-causal, or token-causal under `causal_x0`
  xt -> xt     bidirectional within a block, or causal under `causal_xt`
  xt -> x0     strictly earlier blocks only
  everywhere   same document

Blocks are indexed from column 0, so the packer must start every document at a
multiple of `block_size` or a block straddles two documents and the
factorization is wrong. `duo.packing` enforces that.
"""

from functools import partial

import torch

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask
except ImportError:  # pragma: no cover - torch < 2.5
    BlockMask = None
    create_block_mask = None


def block_diff_mask(
    b: torch.Tensor,
    h: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    *,
    block_size: int,
    n: int,
    causal_x0: bool = False,
    causal_xt: bool = False,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """True where attention is allowed. `doc_ids` is `(B, 2n)`, already doubled."""
    del h
    q_is_xt = q_idx >= n
    kv_is_xt = kv_idx >= n

    q_pos = torch.where(q_is_xt, q_idx - n, q_idx)
    kv_pos = torch.where(kv_is_xt, kv_idx - n, kv_idx)
    q_block = q_pos // block_size
    kv_block = kv_pos // block_size

    if causal_x0:
        x0_mask = (~q_is_xt) & (~kv_is_xt) & (q_pos >= kv_pos)
    else:
        x0_mask = (~q_is_xt) & (~kv_is_xt) & (q_block >= kv_block)

    if causal_xt:
        xt_mask = q_is_xt & kv_is_xt & (q_block == kv_block) & (q_pos >= kv_pos)
    else:
        xt_mask = q_is_xt & kv_is_xt & (q_block == kv_block)

    cross_mask = q_is_xt & (~kv_is_xt) & (q_block > kv_block)

    mask = x0_mask | xt_mask | cross_mask
    if doc_ids is not None:
        mask = mask & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
    return mask


def _double(doc_ids: torch.Tensor | None) -> torch.Tensor | None:
    return None if doc_ids is None else torch.cat([doc_ids, doc_ids], dim=1)


def _create_block_diff_mask(
    extended_doc_ids: torch.Tensor | None,
    seq_len: int,
    block_size: int,
    causal_x0: bool,
    causal_xt: bool,
    attention_block_size: int | tuple[int, int],
    device: torch.device,
) -> "BlockMask":
    """Construct a mask with doc_ids as tensor data, not a compiled closure guard."""
    assert create_block_mask is not None
    mask_mod = partial(
        block_diff_mask,
        block_size=block_size,
        n=seq_len,
        causal_x0=causal_x0,
        causal_xt=causal_xt,
        doc_ids=extended_doc_ids,
    )
    return create_block_mask(
        mask_mod,
        B=None if extended_doc_ids is None else extended_doc_ids.shape[0],
        H=None,
        Q_LEN=2 * seq_len,
        KV_LEN=2 * seq_len,
        device=device,
        BLOCK_SIZE=attention_block_size,
    )


_compiled_create_block_diff_mask = (
    torch.compile(_create_block_diff_mask, dynamic=False)
    if create_block_mask is not None else None
)


def build_block_mask(
    seq_len: int,
    block_size: int,
    device: torch.device,
    causal_x0: bool = False,
    causal_xt: bool = False,
    doc_ids: torch.Tensor | None = None,
    attention_block_size: int | tuple[int, int] = 128,
    compile_mask: bool = True,
) -> "BlockMask":
    """FlexAttention BlockMask over the doubled row.

    `doc_ids` makes the mask batch-dependent, so it is rebuilt every step rather
    than cached; that is the cost of packing on this path.
    """
    if create_block_mask is None:
        raise RuntimeError("FlexAttention is unavailable; use build_dense_mask")
    extended = _double(doc_ids)
    constructor = (
        _compiled_create_block_diff_mask
        if compile_mask else _create_block_diff_mask
    )
    assert constructor is not None
    return constructor(
        extended, seq_len, block_size, causal_x0, causal_xt,
        attention_block_size, device,
    )


_STRUCTURE_CACHE: dict[tuple, torch.Tensor] = {}


def _structural_dense_mask(
    seq_len: int,
    block_size: int,
    causal_x0: bool,
    causal_xt: bool,
    device: torch.device,
) -> torch.Tensor:
    """`(2L, 2L)` mask of the position-only rules, without the document conjunct.

    Nothing here depends on the batch, so for a fixed row width it is the same
    mask on every step of a run. Only the document conjunct changes, so this is
    built once and cached; rebuilding it per step was the bulk of the work.

    Held as a broadcast `(2L, 1)` against `(1, 2L)` rather than a meshgrid, so
    the intermediates are two vectors instead of ten `(2L, 2L)` int64 planes.

    The cached tensor is handed out directly, so callers must treat the result
    as read-only.
    """
    key = (seq_len, block_size, causal_x0, causal_xt, str(device))
    cached = _STRUCTURE_CACHE.get(key)
    if cached is not None:
        return cached

    idx = torch.arange(2 * seq_len, device=device)
    mask = block_diff_mask(
        None, None, idx[:, None], idx[None, :],
        block_size=block_size, n=seq_len,
        causal_x0=causal_x0, causal_xt=causal_xt, doc_ids=None,
    )
    _STRUCTURE_CACHE[key] = mask
    return mask


def build_dense_mask(
    seq_len: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
    causal_x0: bool = False,
    causal_xt: bool = False,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boolean `(B, 1, 2L, 2L)` mask for SDPA. True where allowed.

    Read-only: the structural half is cached across calls and shared between the
    masks handed out here.
    """
    total = 2 * seq_len
    structure = _structural_dense_mask(
        seq_len, block_size, causal_x0, causal_xt, device
    )
    if doc_ids is None:
        return structure.expand(batch_size, 1, total, total)

    extended = _double(doc_ids)
    # Comparing the doubled ids against themselves by broadcast keeps the
    # operands at `(B, 2L, 1)` and `(B, 1, 2L)`. Gathering them to `(B, 2L, 2L)`
    # with `doc_ids[b, q_idx]`, the way the FlexAttention `mask_mod` has to,
    # materializes two int64 tensors of that shape -- 537 MiB each at batch 16,
    # seq_len 1024 -- to produce a bool an eighth of the size.
    same_doc = extended[:, :, None] == extended[:, None, :]
    return (structure & same_doc).unsqueeze(1)


def doc_ids_to_positions(doc_ids: torch.Tensor) -> torch.Tensor:
    """Per-document position indices: [0,0,0,1,1] -> [0,1,2,0,1]."""
    batch, length = doc_ids.shape
    device = doc_ids.device
    boundary = torch.cat(
        [torch.ones(batch, 1, dtype=torch.long, device=device),
         (doc_ids[:, 1:] != doc_ids[:, :-1]).long()],
        dim=1,
    )
    global_idx = torch.arange(length, device=device).unsqueeze(0).expand(batch, -1)
    doc_start = torch.cummax(boundary * global_idx, dim=1).values
    return global_idx - doc_start
