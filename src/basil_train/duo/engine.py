"""Continuous-batching decode engine over a preallocated, slot-indexed KV cache.

`duo.sampler` is the reference: one batch moves through the blocks in lockstep,
the clean prefix lives in `X0KVCache` (grown by concatenation, and concatenated
again onto every denoising pass's own keys), and committing a block is its own
forward. It is kept as is, as the reference this engine is checked against.

The engine decodes the same model under the same visibility rules, organised
around one observation: every forward the decode needs is a set of
`block_size`-token *segments*, each one diffusion block of one request, and
every segment's attention is a prefix of its own request's positions.

    clean segment   block b of x0 at sigma 0 (prompt prefill, or committing
                    a finished block): reads positions [0, hi) of its row
    noisy segment   the live block's x_t at sigma_t: reads [0, hi) too --
                    the committed prefix [0, lo) and its own keys [lo, hi)

(`hi` becomes `position + 1` under `causal_x0` / `causal_xt` for that stream.)
So one forward can mix any segments of any requests: each layer first writes
every segment's keys and values into the cache at their positions, then
attends. A request's noisy keys land in its scratch positions [lo, hi), which
its commit later overwrites with the clean keys; a commit of block b and the
first pass of block b+1 run in the same forward, the pass reading the keys
the commit wrote moments earlier in the same layer. Prompt prefill is many
clean segments of one row, block-causal by the same rule.

What that buys over the reference:

  * the cache is written in place (`index_copy_`) and read in place, so no
    pass copies it; finished rows free a slot instead of compacting the cache;
  * continuous batching: requests sit in fixed slots, each at its own block
    and denoising step, and a finished request's slot is refilled from the
    queue at once (prefill is chunked, `prefill_blocks` per forward);
  * a commit costs a segment in the next pass instead of a forward of its own,
    and a finished row's last block is never committed at all;
  * the host only learns what it must: pass counts are known in advance, so
    the one sync per forward is reading back the blocks that just finished;
  * optional CUDA graphs over the forward, one per segment-count bucket;
  * sampling keeps the reference's arithmetic but not its full-vocabulary
    fp64 copy of the distribution; under `compile_sampling` the ancestral
    race's fp64 noise is fused into its argmax rather than materialized.

Attention reads each segment's own slot only. On CUDA that is FlexAttention
with a block mask built directly from the segment table (one query block per
segment, the slot's KV blocks up to its limit), so its cost follows each
row's real length. Elsewhere -- the CPU tests -- the same rule is a dense mask
under SDPA.

Not done, and why. An FP8 cache: neither SDPA nor FlexAttention reads FP8 keys
here, and dequantizing on read would bring back the full copy per pass.
Prompt-prefix sharing: SFT runs left-pad prompts onto the block grid, so a
shared few-shot prefix lands at a different offset in every prompt.

Every forward is bit-identical to the reference's for the same block, and the
sampling arithmetic is the reference's. Randomness comes from the global
generator, as there, but is drawn in a different order: a seeded engine
decode is reproducible and distributed as the reference's, not token-equal to
it. With the noise pinned (as the tests pin it), decodes are token-equal.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from basil_train.duo import sampler as reference
from basil_train.duo.sampler import _budgets, top_p_filter, x0_distribution

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention

    _flex_attention = torch.compile(flex_attention)
except ImportError:  # pragma: no cover - torch < 2.5
    BlockMask = None
    _flex_attention = None

# FlexAttention's KV block, and the granularity the cache length is rounded to.
KV_BLOCK = 128

# Rows of the segment table: slot, block index, sigma-table index (0 = clean),
# and whether the segment reads its row's loophole latent (a noisy pass after
# the block's first).
_SLOT, _BLOCK, _SIGMA, _LATENT = 0, 1, 2, 3


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def bucket_segments(count: int) -> int:
    """Segment count padded to a bucket, so the forward sees few distinct
    shapes (each one a FlexAttention compile and, under graphs, a capture)."""
    if count <= 64:
        return max(8, _round_up(count, 8))
    return _round_up(count, 32)


class SlotKVCache:
    """Keys and values for every slot, one buffer pair per schedule step.

    `(steps, heads, slots * length, head_dim)`: one slot's positions are one
    contiguous run of the flattened key axis, so a schedule step's whole cache
    is a single `(1, H, N, D)` tensor that attention reads in place and a
    forward writes with one `index_copy_`. Steps rather than layers for the
    reason `X0KVCache` gives: a looped layer's keys differ per visit.
    """

    def __init__(self, n_steps, n_heads, n_slots, length, head_dim, *, dtype, device):
        if length % KV_BLOCK:
            raise ValueError(f"cache length {length} must be a multiple of {KV_BLOCK}")
        shape = (n_steps, n_heads, n_slots * length, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.n_slots = n_slots
        self.length = length

    @property
    def nbytes(self) -> int:
        return 2 * self.keys.numel() * self.keys.element_size()


def segment_block_mask(seg_slot, seg_lo, seg_hi, *, block_size, length, n_slots,
                       mask_mod):
    """FlexAttention block mask for a segment batch, built without a dense pass.

    One query block per segment (`block_size` queries), whose keys are its
    slot's first `ceil(limit / KV_BLOCK)` KV blocks. A KV block every query of
    the segment reads in full is a "full" block and skips `mask_mod`; the rest
    are partial. `seg_lo`/`seg_hi` are the segment's smallest and largest key
    limit (equal unless its stream is causal). Pure tensor arithmetic: no host
    sync, so it can sit inside a CUDA graph.
    """
    per_slot = length // KV_BLOCK
    first = seg_slot * per_slot
    full = torch.div(seg_lo, KV_BLOCK, rounding_mode="floor")
    partial = torch.div(seg_hi + KV_BLOCK - 1, KV_BLOCK, rounding_mode="floor") - full
    offsets = torch.arange(per_slot, device=seg_slot.device)
    last = (first + per_slot - 1)[:, None]
    full_idx = torch.minimum(first[:, None] + offsets, last)
    part_idx = torch.minimum(first[:, None] + full[:, None] + offsets, last)
    n_queries = seg_slot.shape[0] * block_size
    as_mask = lambda t: t[None, None].to(torch.int32)  # noqa: E731
    return BlockMask.from_kv_blocks(
        as_mask(partial), as_mask(part_idx), as_mask(full), as_mask(full_idx),
        BLOCK_SIZE=(block_size, KV_BLOCK), mask_mod=mask_mod,
        seq_lengths=(n_queries, n_slots * length), compute_q_blocks=False,
    )


class _StepAttention:
    """One forward's view of the cache: where each query token writes its key
    and value, and which keys it may read. Indexed by schedule step, it hands
    each block the `kv_store` callable `DDiTBlock.forward` takes."""

    def __init__(self, cache, write_index, q_slot, q_limit, segments, backend):
        self.cache = cache
        self.write_index = write_index
        self.backend = backend
        length = cache.length
        if backend == "flex":
            def mask_mod(b, h, q_idx, kv_idx):
                return (kv_idx // length == q_slot[q_idx]) & (kv_idx % length < q_limit[q_idx])

            seg_slot, seg_lo, seg_hi, block_size = segments
            # The kernel's query tile has to divide the one-segment query block.
            self.kernel_options = {"BLOCK_M": math.gcd(block_size, 64), "BLOCK_N": 64}
            self.block_mask = segment_block_mask(
                seg_slot, seg_lo, seg_hi, block_size=block_size,
                length=length, n_slots=cache.n_slots, mask_mod=mask_mod,
            )
        else:
            keys = torch.arange(cache.n_slots * length, device=q_slot.device)
            self.dense_mask = (
                (keys[None] // length == q_slot[:, None])
                & (keys[None] % length < q_limit[:, None])
            )[None, None]

    def __getitem__(self, step):
        def attend(q, k, v):
            keys, values = self.cache.keys[step], self.cache.values[step]
            keys.index_copy_(1, self.write_index, k[0].to(keys.dtype))
            values.index_copy_(1, self.write_index, v[0].to(values.dtype))
            if self.backend == "flex":
                return _flex_attention(
                    q, keys[None], values[None], block_mask=self.block_mask,
                    kernel_options=self.kernel_options,
                )
            return F.scaled_dot_product_attention(
                q, keys[None], values[None], attn_mask=self.dense_mask,
            )

        return attend


# ---- sampling ----


def _posterior_choice(p_xt, sampled_x0, xt, alpha_s, alpha_t, vocab_size):
    """The three-way draw of `sample_uniform_posterior`, given `p(x_t)` and
    the model's x0 draw rather than the probabilities they come from."""
    alpha_t = alpha_t.expand_as(p_xt).to(p_xt.dtype)
    alpha_s = alpha_s.expand_as(p_xt).to(p_xt.dtype)
    denominator = alpha_t * vocab_size * p_xt + (1 - alpha_t)
    threshold = torch.rand_like(p_xt)
    alpha_ts = alpha_t / alpha_s
    uniform_prob = ((1 - alpha_ts) * (1 - alpha_s) / denominator).clamp(0.0, 1.0)
    keep_prob = (
        (alpha_t * vocab_size * p_xt + alpha_ts - alpha_t) / denominator
    ).clamp(0.0, 1.0)
    uniform_draw = torch.randint(0, vocab_size, xt.shape, device=xt.device)
    keep_or_resample = torch.where(
        (uniform_prob + keep_prob).clamp(max=1.0) > threshold, xt, sampled_x0
    )
    return torch.where(uniform_prob > threshold, uniform_draw, keep_or_resample)


def exponential_race(probs, dtype):
    """`sample_categorical` with the race run in `dtype`: `argmax(p / E)`,
    `E ~ Exp(1)`. Compiled, the noise, the upcast and the argmax fuse into one
    reduction, and no `(rows, block, V)` fp64 tensor is ever written."""
    race = 1e-10 - (torch.rand(probs.shape, dtype=dtype, device=probs.device) + 1e-10).log()
    return (probs.to(dtype) / race).argmax(dim=-1)


def ancestral_draw(logits, xt, alpha_s, alpha_t, last, *, temperature, top_p,
                   vocab_size, use_float64, greedy_final, race=exponential_race):
    """One ancestral pass for a batch of rows, each at its own step.

    The reference's arithmetic, op for op: the x0 distribution in the logits'
    dtype, then `p(x_t)` and the exponential race of `sample_categorical` in
    fp64 (under `sampling_use_float64`). What it drops is the materialized
    fp64 copy of the distribution: each fp64 quantity is cast where it is
    used, and `race` may be the compiled `exponential_race`.
    """
    probs = top_p_filter(x0_distribution(logits, temperature), top_p)
    dtype = torch.float64 if use_float64 else probs.dtype
    p_xt = torch.gather(probs, -1, xt.unsqueeze(-1)).squeeze(-1).to(dtype)
    sampled = race(probs, dtype)
    drawn = _posterior_choice(p_xt, sampled, xt, alpha_s, alpha_t, vocab_size)
    if greedy_final:
        drawn = torch.where(last, probs.argmax(dim=-1), drawn)
    return drawn


def confidence_draw(logits, open_positions, *, score, commit_k, temperature, top_p,
                    use_float64):
    """One confidence pass: the drawn tokens and which open positions commit.

    Scores are the reference's, read off the T = 1 softmax in the logits'
    dtype -- ties and all, so positions commit in the same order -- with the
    fp64 upcast applied to the reduced values rather than the whole
    distribution (exact for `top1` and `margin`, whose operands are bf16
    values either way). The top `commit_k` open positions commit; the scatter
    replaces the reference's boolean-mask indexing, which syncs. `score =
    "left"` (engine only) ranks by position instead: each block fills strictly
    left to right, as an autoregressive model would write it.
    """
    probs = F.softmax(logits, dim=-1)
    dtype = torch.float64 if use_float64 else probs.dtype
    if score == "left":
        positions = torch.arange(probs.shape[1], device=probs.device, dtype=dtype)
        scores = (-positions).expand(probs.shape[:2])
    elif score == "top1":
        scores = probs.max(dim=-1).values.to(dtype)
    elif score == "margin":
        top2 = probs.topk(2, dim=-1).values.to(dtype)
        scores = top2[..., 0] - top2[..., 1]
    else:
        wide = probs.to(dtype)
        scores = (wide * wide.clamp_min(1e-12).log()).sum(dim=-1)
    scores = scores.to(torch.float32)

    if temperature == 0.0:
        drawn = probs.argmax(dim=-1)
    else:
        draw_probs = probs if temperature == 1.0 else x0_distribution(logits, temperature)
        draw_probs = top_p_filter(draw_probs.to(dtype), top_p)
        drawn = torch.multinomial(
            draw_probs.reshape(-1, draw_probs.shape[-1]), 1
        ).reshape(draw_probs.shape[:-1])

    masked = scores.masked_fill(~open_positions, float("-inf"))
    top_values, top_cols = masked.topk(min(commit_k, masked.shape[1]), dim=1)
    commit = torch.zeros_like(open_positions).scatter_(1, top_cols, torch.isfinite(top_values))
    return drawn, commit


def entropy_bounded_keep(entropy, valid, budget):
    """DiffusionGemma's selection rule: sort the valid positions by entropy
    (ties by position) and keep the longest prefix whose entropy, before its
    last member, is within `budget` -- k = max{m : sum_{j<m} e_(j) <= b}, so
    at least one position whenever any is valid."""
    ranked = entropy.masked_fill(~valid, float("inf"))
    order = torch.argsort(ranked, dim=1, stable=True)
    sorted_entropy = torch.gather(ranked, 1, order)
    before = torch.cumsum(sorted_entropy, dim=1) - sorted_entropy
    keep_sorted = (before <= budget) & torch.isfinite(sorted_entropy)
    return torch.zeros_like(valid).scatter_(1, order, keep_sorted)


def entropy_draw(logits, xt, valid, previous, first, last, tau, *, budget, stop_entropy,
                 vocab_size, top_p=1.0):
    """One pass of the entropy-bounded resampler for a batch of rows.

    DiffusionGemma's Algorithm 1 on one block: `p = softmax(L / tau)`; a row
    stops once, past its first pass, its argmax is unchanged and its mean
    entropy is at most `stop_entropy`, or at its last pass, and then takes the
    argmax. Otherwise every valid position draws from `p`, the
    `entropy_bounded_keep` positions keep their draw, and the rest are
    re-noised to uniform tokens. Returns the new block, this pass's argmax,
    the stop flags and the number of positions kept.

    `top_p < 1` draws from the nucleus of `p` (`top_p_filter`) instead of all
    of it. The entropies that decide what is kept and when a row stops stay
    those of the whole `p`: top-p only keeps tail tokens out of the draws.
    """
    z = logits.float() / tau
    log_probs = torch.log_softmax(z, dim=-1)
    entropy = torch.special.entr(log_probs.exp()).sum(dim=-1)  # 0 log 0 = 0
    argmax = logits.argmax(dim=-1)
    n_valid = valid.sum(dim=1).clamp(min=1)
    mean_entropy = (entropy * valid).sum(dim=1) / n_valid
    unchanged = ((argmax == previous) | ~valid).all(dim=1)
    stop = (~first & unchanged & (mean_entropy <= stop_entropy)) | last

    gumbel = -torch.log(-torch.log(torch.rand_like(z).clamp_min(1e-20)))
    if top_p < 1.0:
        # log 0 = -inf: tokens outside the nucleus never win the race.
        z = torch.log(top_p_filter(log_probs.exp(), top_p))
    drawn = (z + gumbel).argmax(dim=-1)
    keep = entropy_bounded_keep(entropy, valid, budget)
    noise = torch.randint(0, vocab_size, xt.shape, device=xt.device)
    resampled = torch.where(keep, drawn, noise)
    block = torch.where(valid, torch.where(stop[:, None], argmax, resampled), xt)
    return block, argmax, stop, keep.sum(dim=1)


@dataclass(frozen=True)
class RepetitionPenalty:
    """DRY ("don't repeat yourself") settings for `generate_l2r`.

    A token that would extend a stretch of text already written earlier in the
    answer -- the text just before a position matches an earlier passage, and
    this token followed it there -- loses `multiplier * base ** (n -
    allowed_length)` from its logit, n the length of the match (from
    `allowed_length` up; capped at `max_match`). Matches are looked for in the
    last `window` answer tokens, the prompt excluded.
    """

    multiplier: float = 0.8
    base: float = 1.75
    allowed_length: int = 4
    window: int = 2048
    max_match: int = 32


def repetition_penalty(sequence, query_end, *, multiplier, base, allowed_length,
                       max_match, vocab_size):
    """`(rows, queries, vocab)` DRY penalties.

    `sequence` is `(rows, L)` tokens, -1 where there is none; `query_end` is
    `(rows, queries)`, the index of the last token before each query position.
    For every earlier index j, the match length is how many tokens ending at j
    equal those ending at the query's end; the token after j is what would
    continue that match, and takes the largest penalty any match gives it.
    """
    rows, length = sequence.shape
    ends = torch.arange(length - 1, device=sequence.device)
    alive = ends[None, None, :] < query_end[:, :, None]  # strictly earlier
    match = torch.zeros(alive.shape, dtype=torch.int32, device=sequence.device)
    for t in range(max_match):
        here = sequence[:, (ends - t).clamp(min=0)]  # (rows, L - 1)
        there = sequence.gather(1, (query_end - t).clamp(min=0))  # (rows, queries)
        same = (here[:, None, :] == there[:, :, None]) & (here[:, None, :] >= 0)
        same &= ((ends - t) >= 0)[None, None, :] & ((query_end - t) >= 0)[:, :, None]
        alive = alive & same
        match += alive
    follower = sequence[:, 1:]
    exponent = (match - allowed_length).clamp(min=0).float()
    penalty = torch.where(
        (match >= allowed_length) & (follower[:, None, :] >= 0),
        multiplier * base ** exponent, torch.zeros((), device=sequence.device),
    )
    out = torch.zeros(rows, query_end.shape[1], vocab_size, device=sequence.device)
    index = follower.clamp(min=0)[:, None, :].expand_as(penalty)
    return out.scatter_reduce_(2, index, penalty, reduce="amax")


# ---- the engine ----


@dataclass
class _Row:
    """Host-side state of one request in a slot."""

    request: int
    slot: int
    length: int  # first generated position: the prompt's end, or a forced close's
    end: int  # first position past the budget
    block: int  # live block
    prefilled: int  # clean blocks written to the cache
    passes_done: int = 0
    passes_total: int = 0
    commit: int | None = None  # block to commit in the next forward
    thinking: bool = True  # no `</think>` in the answer yet
    sigma: int = 1  # the live block's sigma-table index for its next pass


class DecodeEngine:
    """Batched decoding of one `DuoInference`, as `duo.sampler` decodes it.

    `generate` and `generate_l2r` take the reference decoders' arguments and
    return their answers. `max_batch` requests decode concurrently; the rest
    wait in a queue. `prefill_blocks` bounds the prompt blocks one forward
    prefills. `cuda_graphs` replays each segment-count bucket's forward from a
    CUDA graph; `compile_sampling` fuses the ancestral decoder's fp64 race.

    On CUDA the model's Linear weights are cast to bf16 in place (see
    `cast_linear_weights`), which leaves every forward bit-identical under the
    bf16 autocast inference runs in, and the model unfit for training.
    """

    def __init__(
        self,
        inference,
        *,
        max_batch: int = 32,
        prefill_blocks: int = 64,
        attention: str | None = None,
        cuda_graphs: bool = False,
        compile_sampling: bool = False,
        cast_weights: bool = True,
    ):
        self.inference = inference
        self.model = inference.model
        if self.model.training:
            raise ValueError("decode with the model in eval mode")
        self.device = inference.device
        self.backbone = self.model.backbone
        args = inference.args
        self.args = args
        self.block_size = inference.block_size
        self.seq_len = inference.seq_len
        self.vocab_size = inference.vocab_size
        self.max_batch = int(max_batch)
        self.prefill_blocks = int(prefill_blocks)
        self.on_cuda = self.device.type == "cuda"
        if attention is None:
            attention = "flex" if self.on_cuda and _flex_attention is not None else "dense"
        if attention not in ("flex", "dense"):
            raise ValueError(f"attention must be 'flex' or 'dense', got {attention!r}")
        if attention == "flex" and self.block_size % 16:
            raise ValueError(
                f"flex attention needs block_size to be a multiple of 16, got {self.block_size}"
            )
        self.attention = attention
        if cuda_graphs and not self.on_cuda:
            raise ValueError("cuda_graphs needs a CUDA device")
        self.cuda_graphs = cuda_graphs
        if self.on_cuda and cast_weights:
            cast_linear_weights(self.model)

        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_steps = len(self.backbone._schedule()[0])
        self.loophole = inference.loophole
        self.cache: SlotKVCache | None = None
        self._graphs: dict[tuple[int, int], tuple] = {}
        self._graph_pool = None
        # Only the race is compiled: inductor's softmax rounds differently from
        # eager's, which would reorder the bf16 ties the reference ranks by.
        self._race = exponential_race
        if compile_sampling:
            self._race = torch.compile(exponential_race, dynamic=True)

    # ---- state ----

    def _allocate(self, length: int) -> None:
        """Cache and per-slot state for rows up to `length` positions. Kept
        across calls and only regrown, so the graphs stay valid."""
        length = _round_up(length, math.lcm(KV_BLOCK, self.block_size))
        if self.cache is not None and self.cache.length >= length:
            return
        n_slots = self.max_batch + 1  # the last slot takes padding segments
        dtype = torch.bfloat16 if self.on_cuda else self.backbone.output.weight.dtype
        self.cache = None
        self._graphs.clear()
        self.cache = SlotKVCache(
            self.n_steps, self.n_heads, n_slots, length, self.dim // self.n_heads,
            dtype=dtype, device=self.device,
        )
        self.x0 = torch.full(
            (n_slots, length), self.inference.pad_id, dtype=torch.long, device=self.device
        )
        self.xt = torch.zeros(n_slots, self.block_size, dtype=torch.long, device=self.device)
        self.valid = torch.zeros(n_slots, self.block_size, dtype=torch.bool, device=self.device)
        self.frozen = torch.zeros_like(self.valid)
        self.previous = torch.zeros_like(self.xt)  # last pass's argmax
        # The latent is the residual stream, which stays in the embeddings'
        # dtype (fp32) under autocast; storing it narrower would round it.
        self.latent = torch.zeros(
            n_slots, self.block_size, self.dim,
            dtype=self.backbone.tok_embeddings.embedding.dtype, device=self.device,
        )

    def _tensor(self, data, dtype=torch.long):
        """A host list on the device without stalling it."""
        host = torch.tensor(data, dtype=dtype)
        if self.on_cuda:
            return host.pin_memory().to(self.device, non_blocking=True)
        return host

    # ---- the forward ----

    @torch.no_grad()
    def _forward(self, table, sigmas):
        """Hidden states and latents of a segment batch.

        `table` is `(4, S)`: slot, block, sigma-table index and latent flag per
        segment (index 0 is the clean stream's sigma 0, noisy segments come
        first).
        Everything else is derived here on the device, so under CUDA graphs
        the table is the only per-step input.
        """
        bs, length = self.block_size, self.cache.length
        seg_slot, seg_block, seg_sigma = table[_SLOT], table[_BLOCK], table[_SIGMA]
        seg_latent = table[_LATENT] > 0
        n_segments = seg_slot.shape[0]
        noisy = seg_sigma > 0
        lo = seg_block * bs
        positions = lo[:, None] + torch.arange(bs, device=self.device)
        tokens = torch.where(
            noisy[:, None], self.xt[seg_slot], self.x0[seg_slot[:, None], positions]
        )
        # Each stream reads up to its block's end, or token-causally.
        block_end = (lo + bs)[:, None].expand_as(positions)
        noisy_limit = positions + 1 if self.args.causal_xt else block_end
        clean_limit = positions + 1 if self.args.causal_x0 else block_end
        limits = torch.where(noisy[:, None], noisy_limit, clean_limit)
        segments = (seg_slot, limits[:, 0], limits[:, -1], bs)
        attention = _StepAttention(
            self.cache,
            (seg_slot[:, None] * length + positions).reshape(-1),
            seg_slot.repeat_interleave(bs),
            limits.reshape(-1),
            segments,
            self.attention,
        )
        backbone = self.backbone
        n_tokens = n_segments * bs
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(tokens.reshape(1, n_tokens))
            if self.loophole:
                # Zero for clean segments and a block's first pass:
                # `LoopholeNorm` has no bias, so that adds exactly nothing, as
                # the reference's skipped add does.
                latent = torch.where(
                    seg_latent[:, None, None], self.latent[seg_slot], 0.0
                ).to(self.latent.dtype)
                hidden = backbone.add_latent(hidden, latent.reshape(1, n_tokens, -1))
            cond = backbone.conditioning(sigmas[seg_sigma][None])
            if cond is not None:
                cond = cond.repeat_interleave(bs, dim=1)
            out = backbone(
                hidden, positions.reshape(1, n_tokens), cond, None,
                kv_stores=attention, return_latent=self.loophole,
            )
        if self.loophole:
            return out
        return out, None

    def _run(self, table, sigmas):
        if not self.cuda_graphs:
            return self._forward(table, sigmas)
        # The sigma table's length is the decoder's pass count.
        key = (table.shape[1], sigmas.shape[0])
        if key not in self._graphs:
            self._graphs[key] = self._capture(table, sigmas)
        graph, static_table, static_sigmas, outputs = self._graphs[key]
        static_table.copy_(table)
        static_sigmas.copy_(sigmas)
        graph.replay()
        return outputs

    def _capture(self, table, sigmas):
        """A CUDA graph of `_forward` for one segment count and sigma table.

        The warmup forwards compile FlexAttention for the shape and write
        keys into the cache at the table's positions; the replay right after
        capture rewrites every one of them, so they leave nothing behind.
        """
        static_table, static_sigmas = table.clone(), sigmas.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static_table, static_sigmas)
        torch.cuda.current_stream().wait_stream(stream)
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            outputs = self._forward(static_table, static_sigmas)
        return graph, static_table, static_sigmas, outputs

    # ---- decoding ----

    @torch.no_grad()
    def generate(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int | list[int] = 256,
        steps_per_block: int = 16,
        temperature: float = 1.0,
        top_p: float = 1.0,
        greedy_final: bool = True,
        stop_on_eos: bool = True,
        stop_strings: list[list[str]] | None = None,
        think_budget: int | None = None,
        progress=None,
    ) -> list[list[int]]:
        """`duo.sampler.generate`, batched continuously, plus `think_budget`
        and `progress` (see `_decode`)."""
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must lie in (0, 1], got {top_p}")
        steps_per_block = int(steps_per_block)
        if steps_per_block < 1:
            raise ValueError(f"steps_per_block must be >= 1, got {steps_per_block}")
        use_float64 = self.args.sampling_use_float64
        ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=self.device)
        alphas = self.inference.noise.alpha_t(ts)

        def passes(n_valid):
            return steps_per_block

        def sample(logits, rows, slots, pass_index):
            alpha_t = alphas[pass_index][:, None]
            alpha_s = alphas[pass_index + 1][:, None]
            last = (pass_index == steps_per_block - 1)[:, None]
            xt = self.xt[slots]
            drawn = ancestral_draw(
                logits, xt, alpha_s, alpha_t, last, temperature=temperature,
                top_p=top_p, vocab_size=self.vocab_size, use_float64=use_float64,
                greedy_final=greedy_final, race=self._race,
            )
            self.xt[slots] = torch.where(self.valid[slots], drawn, xt)

        return self._decode(prompts, max_new_tokens, stop_on_eos, stop_strings,
                            alphas, passes, sample, think_budget, progress)

    @torch.no_grad()
    def generate_l2r(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int | list[int] = 256,
        score: str = "top1",
        commit_k: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        stop_strings: list[list[str]] | None = None,
        think_budget: int | None = None,
        progress=None,
        repetition: RepetitionPenalty | None = None,
    ) -> list[list[int]]:
        """`duo.sampler.generate_l2r`, batched continuously, plus
        `think_budget` and `progress` (see `_decode`) and an optional DRY
        `repetition` penalty.

        The penalty reads each row's own answer: its committed tokens before
        the live block, and in the block the committed tokens and this pass's
        argmax elsewhere. It applies to the logits before positions are
        ranked, so a position whose best token would continue a copy is both
        steered off it and committed later. Off (None), decoding is unchanged.
        """
        if score not in ("top1", "margin", "entropy", "left"):
            raise ValueError(
                f"score must be 'top1', 'margin', 'entropy' or 'left', got {score!r}")
        commit_k = int(commit_k)
        if commit_k < 1:
            raise ValueError(f"commit_k must be >= 1, got {commit_k}")
        use_float64 = self.args.sampling_use_float64
        n_passes = (self.block_size + commit_k - 1) // commit_k
        ts = torch.linspace(1.0, 0.0, n_passes + 1, device=self.device)
        alphas = self.inference.noise.alpha_t(ts)

        def passes(n_valid):
            # The reference stops a block's passes once nothing is open; each
            # pass commits `commit_k` while that many are open, so the count
            # is known up front.
            return min(n_passes, -(-n_valid // commit_k))

        def sample(logits, rows, slots, pass_index):
            open_positions = self.valid[slots] & ~self.frozen[slots]
            if repetition is not None:
                logits = logits.float() - self._repetition(logits, rows, slots, repetition)
            drawn, commit = confidence_draw(
                logits, open_positions, score=score, commit_k=commit_k,
                temperature=temperature, top_p=top_p, use_float64=use_float64,
            )
            self.xt[slots] = torch.where(commit, drawn, self.xt[slots])
            self.frozen[slots] = self.frozen[slots] | commit

        return self._decode(prompts, max_new_tokens, stop_on_eos, stop_strings,
                            alphas, passes, sample, think_budget, progress)

    @torch.no_grad()
    def generate_entropy(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int | list[int] = 256,
        max_passes: int | None = None,
        budget: float = 0.1,
        stop_entropy: float = 0.005,
        tau_max: float = 0.8,
        tau_min: float = 0.4,
        noise_level: str = "kept",
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        stop_strings: list[list[str]] | None = None,
        think_budget: int | None = None,
        progress=None,
    ) -> list[list[int]]:
        """DiffusionGemma's entropy-bounded resampler, per block (see
        `entropy_draw`; defaults from its Table 2, `max_passes` the block size).

        Nothing is frozen: each pass keeps its surest draws and re-noises the
        rest to uniform tokens, so any position can be revised, and a block
        ends as soon as it has settled. The model is told the noise level its
        input is at: `noise_level = "kept"` (default) sets alpha to the block's
        fraction of clean positions -- kept draws plus any prompt or padding --
        as the uniform forward process would; "schedule" uses pass n of N's
        t = n / N instead, as the ancestral decoder does. `top_p` draws from
        the nucleus of each pass's tempered distribution (`entropy_draw`).
        """
        if noise_level not in ("kept", "schedule"):
            raise ValueError(f"noise_level must be 'kept' or 'schedule', got {noise_level!r}")
        bs = self.block_size
        n_passes = int(max_passes or bs)
        if n_passes < 1 or budget < 0 or stop_entropy < 0 or not 0 < tau_min <= tau_max:
            raise ValueError("need max_passes >= 1, budget, stop_entropy >= 0, 0 < tau_min <= tau_max")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must lie in (0, 1], got {top_p}")
        # Sigma table, as index - 1: "kept" -> c clean positions of bs, at
        # t = 1 - c / bs; "schedule" -> pass n, at t = 1 - n / N.
        steps = bs if noise_level == "kept" else n_passes
        alphas = self.inference.noise.alpha_t(
            1.0 - torch.arange(steps + 1, device=self.device) / steps)
        taus = (tau_max - tau_min) * (1.0 - torch.arange(n_passes, device=self.device)
                                      / n_passes) + tau_min

        def passes(n_valid):
            return n_passes

        def first_sigma(n_valid):
            return 1 + (bs - n_valid if noise_level == "kept" else 0)

        def sample(logits, rows, slots, pass_index):
            valid = self.valid[slots]
            block, argmax, stop, kept = entropy_draw(
                logits, self.xt[slots], valid, self.previous[slots],
                pass_index == 0, pass_index == n_passes - 1,
                taus[pass_index][:, None, None], budget=budget,
                stop_entropy=stop_entropy, vocab_size=self.vocab_size, top_p=top_p,
            )
            self.xt[slots] = block
            self.previous[slots] = argmax
            clean = kept + (bs - valid.sum(dim=1))
            flags = torch.stack([stop.long(), clean])
            stop_list, clean_list = flags.tolist()  # the per-pass sync
            if noise_level == "kept":
                next_sigma = [1 + c for c in clean_list]
            else:
                next_sigma = [min(r.passes_done + 2, steps + 1) for r in rows]
            return [bool(x) for x in stop_list], next_sigma

        return self._decode(prompts, max_new_tokens, stop_on_eos, stop_strings,
                            alphas, passes, sample, think_budget, progress,
                            first_sigma=first_sigma)

    def _repetition(self, logits, rows, slots, rp):
        """`repetition_penalty` over each row's last `rp.window` answer tokens
        and its live block (committed tokens, this pass's argmax elsewhere)."""
        bs, window = self.block_size, rp.window
        lo = self._tensor([r.block * bs for r in rows])
        start = self._tensor([r.length for r in rows])
        columns = lo[:, None] - window + torch.arange(window, device=self.device)
        answer = (columns >= start[:, None]) & (columns >= 0)
        context = torch.where(answer, self.x0[slots[:, None], columns.clamp(min=0)], -1)
        valid = self.valid[slots]
        guess = torch.where(self.frozen[slots], self.xt[slots], logits.argmax(dim=-1))
        sequence = torch.cat([context, torch.where(valid, guess, -1)], dim=1)
        query_end = (window - 1 + torch.arange(bs, device=self.device)).expand(len(rows), -1)
        return repetition_penalty(
            sequence, query_end, multiplier=rp.multiplier, base=rp.base,
            allowed_length=rp.allowed_length, max_match=rp.max_match,
            vocab_size=logits.shape[-1],
        )

    def _decode(self, prompts, max_new_tokens, stop_on_eos, stop_strings,
                alphas, passes, sample, think_budget=None, progress=None,
                first_sigma=None):
        """The block loop the decoders share.

        A decoder supplies `alphas` (its sigma table, index 0 being the clean
        stream), `passes(n_valid)` (a block's pass budget) and
        `sample(logits, rows, slots, pass_index)`, which updates the live
        blocks in place. By default pass p of a block runs at table index
        1 + p. A decoder that sets the noise level itself gives
        `first_sigma(n_valid)` for a block's first pass, and `sample` returns
        `(finished, next_sigma)`: host lists saying which rows' blocks are done
        early and each row's index for its next pass.

        `think_budget` caps think mode's reasoning: a row that has generated
        that many tokens without a `</think>` has its think block closed at the
        next block boundary. The template's closing text (`\\n</think>\\n\\n`,
        as `ChatTokenizer.target_ids` lays it out) is written into the row as
        context the model does not denoise -- the reference's treatment of a
        prompt tail -- and decoding goes on from there, inside the same
        `max_new_tokens`. The closing tokens are part of the answer returned.
        `self.forced_close` lists the requests it was applied to.

        `progress`, if given, is called with the number of requests that just
        finished, as they finish -- a decode can run for many minutes.
        `self.passes` holds `[denoising passes, blocks]` per request.
        """
        self.forced_close: list[int] = []
        self.passes = [[0, 0] for _ in prompts]
        if not prompts:
            return []
        if think_budget is not None and think_budget < 0:
            raise ValueError(f"think_budget must be >= 0, got {think_budget}")
        tok = self.inference.tokenizer
        think_end = tok.ids["think_end"]
        close = tok.encode_text("\n") + [think_end] + tok.separator_ids
        budgets, stop_strings = _budgets(prompts, max_new_tokens, stop_strings)
        bs = self.block_size
        lengths = [len(p) for p in prompts]
        if max(lengths) + 1 > self.seq_len:
            raise ValueError("a prompt fills the row; build_prompt should have trimmed")
        ends = [min(n + b, self.seq_len) for n, b in zip(lengths, budgets)]
        self._allocate(max(ends))
        # Sigma per table index: 0 is the clean stream, 1 + p is pass p.
        sigmas = torch.cat([
            torch.zeros(1, device=self.device),
            -torch.log(alphas.clamp(min=1e-12)),
        ])
        answers: list[list[int]] = [[] for _ in prompts]
        queue = [i for i in range(len(prompts)) if ends[i] > lengths[i]]
        queue.reverse()  # popped from the end, in order
        if progress is not None and len(queue) < len(prompts):
            progress(len(prompts) - len(queue))  # no budget: done already
        free = list(range(self.max_batch - 1, -1, -1))
        rows: list[_Row] = []
        stop_id, pad = self.inference.stop_id, self.inference.pad_id

        def n_valid(row, block):
            lo, hi = block * bs, (block + 1) * bs
            return max(0, min(row.end, hi) - max(row.length, lo))

        def open_blocks(opened):
            """Fresh noise in each opened row's live block (as `_Decode.blocks`)."""
            if not opened:
                return
            slots = self._tensor([r.slot for r in opened])
            lo = self._tensor([r.block * bs for r in opened])
            length = self._tensor([r.length for r in opened])
            end = self._tensor([r.end for r in opened])
            columns = lo[:, None] + torch.arange(bs, device=self.device)
            valid = (columns >= length[:, None]) & (columns < end[:, None])
            noise = reference.fresh_noise(self.inference, valid.shape)
            self.xt[slots] = torch.where(valid, noise, self.x0[slots[:, None], columns])
            self.valid[slots] = valid
            self.frozen[slots] = False
            for r in opened:
                r.passes_done = 0
                r.passes_total = passes(n_valid(r, r.block))
                r.sigma = 1 if first_sigma is None else first_sigma(n_valid(r, r.block))

        while queue or rows:
            # Admit into free slots.
            admitted = []
            while queue and free:
                request = queue.pop()
                slot = free.pop()
                row = _Row(request, slot, lengths[request], ends[request],
                           block=lengths[request] // bs, prefilled=0)
                prompt = torch.full((self.cache.length,), pad, dtype=torch.long)
                prompt[:row.length] = torch.tensor(prompts[request])
                self.x0[slot] = prompt.pin_memory().to(self.device, non_blocking=True) \
                    if self.on_cuda else prompt
                admitted.append(row)
                rows.append(row)
            open_blocks(admitted)

            # This forward's segments: noisy first, then commits and prefill.
            noisy_rows, clean = [], []
            budget = self.prefill_blocks
            for row in rows:
                if row.commit is not None:
                    clean.append((row.slot, row.commit))
                    row.commit = None
                while row.prefilled < row.block and budget > 0:
                    clean.append((row.slot, row.prefilled))
                    row.prefilled += 1
                    budget -= 1
                if row.prefilled == row.block:
                    noisy_rows.append(row)
            segments = [(r.slot, r.block, r.sigma, int(r.passes_done > 0)) for r in noisy_rows]
            segments += [(slot, block, 0, 0) for slot, block in clean]
            if not segments:
                continue
            padded = bucket_segments(len(segments))
            segments += [(self.max_batch, 0, 0, 0)] * (padded - len(segments))
            table = self._tensor(list(zip(*segments)))
            hidden, latent = self._run(table, sigmas)

            if not noisy_rows:
                continue
            n_noisy = len(noisy_rows)
            slots = table[_SLOT, :n_noisy]
            pass_index = self._tensor([r.passes_done for r in noisy_rows])
            if latent is not None:
                self.latent[slots] = latent[0, :n_noisy * bs].reshape(n_noisy, bs, -1)
            logits = self.inference.logits(hidden[0, :n_noisy * bs]).reshape(n_noisy, bs, -1)
            adaptive = sample(logits, noisy_rows, slots, pass_index)

            # Blocks whose last pass this was: commit to x0, then read them back.
            done = []
            for i, row in enumerate(noisy_rows):
                row.passes_done += 1
                if adaptive is None:
                    row.sigma = 1 + row.passes_done
                else:
                    row.sigma = adaptive[1][i]
                if row.passes_done == row.passes_total or (adaptive and adaptive[0][i]):
                    done.append(row)
            if not done:
                continue
            done_slots = self._tensor([r.slot for r in done])
            columns = self._tensor([r.block * bs for r in done])[:, None] + torch.arange(
                bs, device=self.device)
            committed = torch.where(
                self.valid[done_slots], self.xt[done_slots],
                self.x0[done_slots[:, None], columns],
            )
            self.x0[done_slots[:, None], columns] = committed
            committed_rows = committed.tolist()  # the forward's one sync

            opened, forced, n_finished = [], [], 0
            for row, block_tokens in zip(done, committed_rows):
                self.passes[row.request][0] += row.passes_done
                self.passes[row.request][1] += 1
                lo, hi = row.block * bs, (row.block + 1) * bs
                start, stop = max(row.length, lo), min(row.end, hi)
                tokens = block_tokens[start - lo:stop - lo]
                saw_stop = stop_on_eos and stop_id in tokens
                if saw_stop:
                    tokens = tokens[:tokens.index(stop_id)]
                answer = answers[row.request]
                answer.extend(tokens)
                textual_stop = False
                if stop_strings[row.request]:
                    text = self.inference.decode(answer)
                    textual_stop = any(m and m in text for m in stop_strings[row.request])
                finished = saw_stop or textual_stop or stop >= row.end
                if row.thinking and think_end in tokens:
                    row.thinking = False
                if (not finished and think_budget is not None and row.thinking
                        and len(answer) >= think_budget):
                    # Close the think block at the next block's start.
                    finished = hi + len(close) >= row.end
                    if not finished:
                        answer.extend(close)
                        row.length = hi + len(close)
                        row.thinking = False
                        forced.append(row)
                        self.forced_close.append(row.request)
                if finished:
                    rows.remove(row)
                    free.append(row.slot)
                    n_finished += 1
                else:
                    row.commit = row.block
                    row.block += 1
                    row.prefilled = row.block
                    opened.append(row)
            if forced:
                slots = self._tensor([r.slot for r in forced])
                columns = self._tensor([r.block * bs for r in forced])[:, None] + torch.arange(
                    len(close), device=self.device)
                self.x0[slots[:, None], columns] = self._tensor(close).expand_as(columns)
            open_blocks(opened)
            if progress is not None and n_finished:
                progress(n_finished)

        for answer in answers:
            while answer and answer[-1] == pad:
                answer.pop()
        return answers


def cast_linear_weights(model: nn.Module) -> None:
    """Every `nn.Linear` to bf16, in place.

    The model is held in fp32 and runs under bf16 autocast, which casts every
    Linear weight to bf16 on every forward -- the whole model read in fp32 and
    written in bf16 per pass. Casting once is the same rounding, so each
    forward under autocast is bit-identical; what stays fp32 (embeddings, norm
    weights, the loop and loophole vectors) is not touched.
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.to(torch.bfloat16)
