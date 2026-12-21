"""Block-diffusion attention mask over a packed `[x0; xt]` row.

A training row holds the clean sequence and its noised copy side by side:
indices `[0, L)` are the clean stream `x0` and `[L, 2L)` the noised stream
`xt`, so token `i` appears at `i` and at `L + i`. Attention follows the
block-diffusion factorization (Arriola et al., "Block Diffusion", ICLR 2025,
arXiv:2503.09573):

  clean -> clean   up to and including its own block (token-causal under `causal_x0`)
  noisy -> noisy   only its own block (token-causal within it under `causal_xt`)
  noisy -> clean   only strictly earlier blocks
  clean -> noisy   never

and, for packed rows, only within the same document. Block numbers are counted
from the start of the row, so every document must begin on a multiple of
`block_size`; `duo.packing` guarantees it.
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
    """FlexAttention `mask_mod`: True where query `q_idx` may attend to `kv_idx`.

    `n` is the length of one stream; `doc_ids` is `(B, 2n)`, already doubled.
    """
    del h
    q_noisy, kv_noisy = q_idx >= n, kv_idx >= n
    # Position of each index within its own stream, and the block it is in.
    q_tok, kv_tok = q_idx % n, kv_idx % n
    q_blk, kv_blk = q_tok // block_size, kv_tok // block_size
    same_blk = q_blk == kv_blk
    not_after = q_tok >= kv_tok

    clean_rule = not_after if causal_x0 else q_blk >= kv_blk
    noisy_rule = (same_blk & not_after) if causal_xt else same_blk
    allowed = torch.where(
        q_noisy,
        torch.where(kv_noisy, noisy_rule, q_blk > kv_blk),
        ~kv_noisy & clean_rule,
    )
    if doc_ids is not None:
        allowed = allowed & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
    return allowed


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


def doc_ids_to_index(doc_ids: torch.Tensor) -> torch.Tensor:
    """Dense 0..D-1 document index per token, unique across the whole batch.

    Rows are offset so two rows never share a document index, which is what lets
    the per-document loss reduce with a single scatter.
    """
    batch, _ = doc_ids.shape
    starts = torch.zeros_like(doc_ids)
    starts[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1]).long()
    within = torch.cumsum(starts, dim=1)
    per_row = within[:, -1] + 1
    offsets = torch.cat([per_row.new_zeros(1), torch.cumsum(per_row, 0)[:-1]])
    return within + offsets[:, None]


def attention_pairs(
    doc_ids: torch.Tensor | None,
    block_size: int,
    causal_x0: bool = False,
    causal_xt: bool = False,
    *,
    seq_len: int | None = None,
    batch_size: int = 1,
) -> int:
    """Query-key pairs `block_diff_mask` admits over a batch of doubled rows.

    This is the work attention actually does, which is what MFU should bill:
    the dense `(2L)^2` count charges every pair, but the block structure admits
    about a quarter of them and the document conjunct removes nearly all the
    rest on a packed row -- FlexAttention skips what the mask rules out. Exact
    for any layout, counted per run of (document, block) segments rather than
    assuming documents start on the block grid:

      x0 -> x0   token-causal: n(n+1)/2 per document; block-causal: each
                 segment sees its document through the end of its own block
      xt -> xt   its own segment: s^2, or s(s+1)/2 under `causal_xt`
      xt -> x0   its document's tokens in strictly earlier blocks

    Documents are the consecutive runs of `doc_ids`, as the packer writes them.
    `doc_ids=None` is one document per row, as `DuoDiT.forward` treats it, and
    then `seq_len` and `batch_size` give the shape.
    """
    if doc_ids is None:
        if seq_len is None:
            raise ValueError("attention_pairs needs doc_ids or seq_len")
        doc_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
    doc_ids = doc_ids.detach().to("cpu", torch.long)
    batch, length = doc_ids.shape
    if doc_ids.numel() == 0:
        return 0
    doc = doc_ids_to_index(doc_ids).reshape(-1)
    block = (torch.arange(length) // block_size).expand(batch, -1).reshape(-1)
    n_blocks = (length + block_size - 1) // block_size

    # One segment per consecutive (document, block) run.
    _, seg_len = torch.unique_consecutive(doc * n_blocks + block, return_counts=True)
    starts = torch.cumsum(seg_len, 0) - seg_len
    seg_doc = doc[starts]
    # Tokens of the same document in strictly earlier segments (blocks).
    doc_first = torch.ones_like(seg_doc, dtype=torch.bool)
    doc_first[1:] = seg_doc[1:] != seg_doc[:-1]
    first_start = torch.where(doc_first, starts, torch.zeros_like(starts))
    first_start = torch.cummax(first_start, 0).values
    before = starts - first_start

    if causal_x0:
        _, doc_len = torch.unique_consecutive(doc, return_counts=True)
        x0 = (doc_len * (doc_len + 1) // 2).sum()
    else:
        x0 = (seg_len * (before + seg_len)).sum()
    if causal_xt:
        xt = (seg_len * (seg_len + 1) // 2).sum()
    else:
        xt = (seg_len * seg_len).sum()
    cross = (seg_len * before).sum()
    return int(x0 + xt + cross)
