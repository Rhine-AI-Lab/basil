"""DiT backbone for packed block diffusion.

Ported from hrmtext `usdm/models/dit.py` (branch `main`) with three changes,
all forced by running a doubled `[x0; xt]` row under a packing mask:

  * conditioning is per diffusion block, not per row. `c` stores one clean
    entry plus one entry per noisy block, and a token-to-block index applies
    the compact adaLN projections without repeating their linear work.
  * rotary reads explicit per-document positions, so position 0 recurs at every
    document start. The flash rotary kernel indexes one row-independent table
    and cannot express that, so the rotation is done in plain torch.
  * attention takes an explicit mask (dense bool or a FlexAttention BlockMask).
    The varlen/cu_seqlens path is gone: it can express document isolation but
    not the block-causal cross-stream structure inside a document.

Dropped from the original: softcap (no masked kernel carries it). The
jit-scripted fused residual helpers are plain Python here so `torch.compile`
can see through them. Dropped in this repo's port from duo-titan: the MDLM
`[MASK]` embedding and zeroed time conditioning, the soft-embedding input,
the SwiGLU/RMSNorm/gated-attention block variants, the LeCun init scheme and
the output bias -- none of which the DUO path trains with.

Looped depth (usdm-bench's LoopMDM) is carried, opt-in at this level: a
contiguous run of physical blocks is revisited S times, with S sampled
uniformly during training and fixed at inference. Plain looping adds no
parameters and leaves the state dict identical to the unlooped model of the
same `n_layers`, so a checkpoint crosses the boundary in either direction. One
divergence from the reference: S is drawn from a private CPU generator seeded
identically on every rank rather than from the global device RNG. Under FSDP
the loop count sets how many all-gathers a block issues, so ranks that disagree
on S post mismatched collectives and the step hangs.

Two recurrent-state arms sit on top of it, also from usdm-bench, each opt-in
and zero-initialized so a default looped config keeps the plain forward path:

  * `loop_iter_conditioning` gives every visit its own adaLN condition, by
    adding a sinusoidal embedding of the loop index to the sigma embedding
    before the nonlinearity. Without it a block cannot tell its first visit
    from its eighth, and the loop is a fixed-point iteration with no clock.
  * `loop_input_injection` writes the loop's input back into the stream at the
    top of every visit through `DiagonalWrite`, so a deep loop stays anchored
    to what it was asked rather than free-running from its own last state.

A third choice sets where that recurrent state STARTS, and together with the
prelude write it is what makes the loop Huginn-style (Geiping et al. 2025, and
the "iteration envelope / input injection / latent state" axes of Huang et al.
2026, "Towards Looped Models Done Right"):

  * `loop_state_init = "input"` (the default) enters the loop with the stream
    the head blocks produced, so the state and the injected input start equal.
  * `loop_state_init = "noise"` enters it with fresh `N(0, I/d)` noise, drawn
    every forward and independent of the input, which then reaches the core
    ONLY through the per-visit write. The state is a scratchpad rather than a
    copy of the prompt. This one is not zero-initialized and cannot be: the
    noise replaces the stream at step 0, so the write has to start open or
    nothing of the input gets through. It adds no parameters.

Module names — `tok_embeddings`, `layers`, `norm`, `output` — are chosen to
match what torchtitan's generic `apply_fsdp` wraps.
"""

import math
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention

    # dynamic=False is safe here in a way it is not for length-bucketed
    # batches: packing emits exactly one row width, so there is one graph.
    _flex_attention = torch.compile(flex_attention, dynamic=False)
except ImportError:  # pragma: no cover - torch < 2.5
    BlockMask = None
    _flex_attention = None


def validate_loop_spec(
    layers: typing.Sequence[int],
    n_layers: int,
    train_max_loops: int,
    inference_loops: int,
    input_injection: str | None = None,
    state_init: str = "input",
) -> list[int]:
    """Check a looped-depth spec and return it as a list.

    `layers` names the physical blocks to revisit and must be ordered, unique
    and contiguous: the loop body is executed as a slice, so a gap would
    silently execute the blocks in between it as well.
    """
    layers = [int(i) for i in layers]
    if not layers:
        raise ValueError("loop layers must not be empty")
    if layers != list(range(layers[0], layers[-1] + 1)):
        raise ValueError(
            f"loop layers must be ordered, unique and contiguous, got {layers}"
        )
    if layers[0] < 0 or layers[-1] >= n_layers:
        raise ValueError(f"loop layers {layers} outside 0..{n_layers - 1}")
    if train_max_loops < 1:
        raise ValueError(f"train_max_loops must be >= 1, got {train_max_loops}")
    if inference_loops < 1:
        raise ValueError(f"inference_loops must be >= 1, got {inference_loops}")
    if input_injection not in (None, "prelude", "embed"):
        raise ValueError(
            "loop_input_injection must be None, 'prelude' or 'embed', got "
            f"{input_injection!r}"
        )
    if input_injection == "prelude" and layers[0] == 0:
        raise ValueError(
            "loop_input_injection='prelude' writes the state the head blocks "
            f"hand the loop, but loop layers {layers} start at 0 and leave no "
            "head; use 'embed' to write the token embeddings instead"
        )
    if state_init not in ("input", "noise"):
        raise ValueError(
            f"loop_state_init must be 'input' or 'noise', got {state_init!r}"
        )
    if state_init == "noise" and input_injection is None:
        raise ValueError(
            "loop_state_init='noise' replaces the stream entering the loop, so "
            "without an input write the core never sees the input at all; set "
            "loop_input_injection"
        )
    if state_init == "noise" and input_injection == "embed" and layers[0] > 0:
        raise ValueError(
            "loop_state_init='noise' with loop_input_injection='embed' discards "
            f"the head blocks' output (loop layers {layers} leave "
            f"{layers[0]} head block(s)), so they would train on nothing; use "
            "'prelude' to write their output instead"
        )
    return layers


def expected_executed_layers(
    n_layers: int,
    loop_layers: typing.Sequence[int] | None,
    train_max_loops: int,
) -> float:
    """Blocks executed per forward, in expectation over a uniform S.

    Only the looped run is multiplied; the head and tail run once. Used for the
    FLOP estimate, which is a training-time average rather than one step's.
    """
    if not loop_layers:
        return float(n_layers)
    body = len(loop_layers)
    mean_loops = (train_max_loops + 1) / 2
    return float(n_layers - body) + body * mean_loops


def bias_dropout_add_scale(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float,
    training: bool,
) -> torch.Tensor:
    if bias is not None:
        out = scale * F.dropout(x + bias, p=prob, training=training)
    else:
        out = scale * F.dropout(x, p=prob, training=training)
    if residual is not None:
        out = residual + out
    return out


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        # Normalized in the activation dtype, with the scale fused in. ATen's
        # layer_norm already accumulates its statistics in fp32 for a half input,
        # so upcasting the activation first bought no accuracy -- it only saved
        # an fp32 copy of every activation for the backward and doubled the
        # kernel's bandwidth. At the 1b config that copy is 9.4 GiB across the
        # two norms of 24 blocks at local_batch 16.
        #
        # Fusing the scale also removes a rounding: the old form rounded the
        # normalized value to bf16 and then multiplied, which measures 2x further
        # from an fp64 reference than doing both at once.
        #
        # The autocast guard stays: `F.layer_norm` is on autocast's fp32 list, so
        # under a future autocast region it would silently upcast again.
        with torch.amp.autocast("cuda", enabled=False):
            return F.layer_norm(x, [self.dim], self.weight.to(x.dtype))


def gelu_mlp(dim: int, mlp_ratio: int) -> nn.Sequential:
    """The two-matrix GELU-tanh MLP, biases on."""
    return nn.Sequential(
        nn.Linear(dim, mlp_ratio * dim, bias=True),
        nn.GELU(approximate="tanh"),
        nn.Linear(mlp_ratio * dim, dim, bias=True),
    )


def _adaLN_chunk(modulation: torch.Tensor, n_chunks: int):
    """Split an adaLN projection into chunks broadcastable over `x`.

    `(B, S, n*dim)` is already per token and needs no reshaping. `(B, n*dim)`
    is one vector per row and gets a length-1 sequence axis to broadcast.
    """
    if modulation.ndim == 3:
        return modulation.chunk(n_chunks, dim=-1)
    if modulation.ndim == 2:
        return modulation[:, None].chunk(n_chunks, dim=-1)
    raise ValueError(f"unexpected conditioning rank {modulation.ndim}")


def _expand_compact_modulation(
    modulation: torch.Tensor, cond_index: torch.Tensor | None
):
    """Expand structured clean/block conditioning to token shape.

    Compact conditioning is `(B, 1 + n_blocks, D)`: entry zero belongs to the
    entire clean stream and the remaining entries are consecutive noisy
    blocks. Exploiting that layout avoids a generic gather and its scatter-add
    backward while retaining the compact adaLN projection.
    """
    if cond_index is None:
        return modulation
    total_seq = cond_index.shape[1]
    seq_len = total_seq // 2
    n_blocks = modulation.shape[1] - 1
    block_size = (seq_len + n_blocks - 1) // n_blocks
    clean = modulation[:, :1].expand(-1, seq_len, -1)
    noisy = modulation[:, 1:].repeat_interleave(
        block_size, dim=1, output_size=n_blocks * block_size
    )
    return torch.cat((clean, noisy[:, :seq_len]), dim=1)


class Rotary(nn.Module):
    """Rotary tables from explicit position ids."""

    def __init__(self, dim, base=10_000):
        super().__init__()
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype = None):
        """`(B, S)` -> two `(B, S, 1, dim // 2)` tables, broadcast-ready.

        Built in fp32 and returned in `dtype`, already carrying the head axis, so
        a stack of blocks shares one cast. Casting inside `apply_rotary` instead
        repeated it four times per block -- once per table, per query and key.
        """
        freqs = position_ids.to(self.inv_freq.dtype)[..., None] * self.inv_freq
        cos, sin = freqs.cos()[:, :, None, :], freqs.sin()[:, :, None, :]
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`x`: `(B, S, H, D)`, `cos`/`sin`: `(B, S, 1, D // 2)`. Halved convention."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class DDiTBlock(nn.Module):
    def __init__(self, dim, n_heads, adaLN, cond_dim=None, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.adaLN = adaLN
        self.dropout = dropout

        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)

        self.norm2 = LayerNorm(dim)
        self.mlp = gelu_mlp(dim, mlp_ratio)

        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def _attend(self, q, k, v, attn_mask):
        """q/k/v: `(B, H, S, D)`."""
        if BlockMask is not None and isinstance(attn_mask, BlockMask):
            return _flex_attention(q, k, v, block_mask=attn_mask)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

    def forward(
        self, x, rotary_cos_sin, c=None, *, attn_mask=None, cond_index=None,
        past_kv=None, return_kv=False, kv_store=None,
    ):
        """`past_kv` prepends cached keys/values; `return_kv` hands back the
        ones this call computed, before that concatenation.

        Only the sampler uses them. A cached decode replays the clean stream's
        keys instead of recomputing it every denoising step, which is sound
        because `duo.mask` never lets an `x0` query see an `xt` key -- see
        `DuoInference.extend_x0_cache`. Both default off, so the training path
        is byte-identical to what it was before the cache existed.

        `kv_store` is the decode engine's alternative to both: a callable
        `(q, k, v) -> attention` that writes this call's keys and values into a
        preallocated cache in place and attends over it (`duo.engine`).
        """
        batch, seq, _ = x.shape
        x_skip = x
        x = self.norm1(x)

        if self.adaLN:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
             gate_mlp) = _adaLN_chunk(self.adaLN_modulation(c), 6)
            shift_msa = _expand_compact_modulation(shift_msa, cond_index)
            scale_msa = _expand_compact_modulation(scale_msa, cond_index)
            x = modulate(x, shift_msa, scale_msa)

        qkv = self.attn_qkv(x).view(batch, seq, 3, self.n_heads, -1)
        with torch.amp.autocast("cuda", enabled=False):
            cos, sin = rotary_cos_sin
            # Original Duo keeps the complete q/k/v projection in one
            # autocast dtype.  Rotary itself is evaluated outside autocast,
            # but its tables are explicitly converted to qkv's dtype.  Keep
            # that invariant here as FlexAttention requires q, k and v to
            # have identical dtypes.
            cos = cos.to(qkv.dtype)
            sin = sin.to(qkv.dtype)
            q = apply_rotary(qkv[:, :, 0], cos, sin).to(qkv.dtype)
            k = apply_rotary(qkv[:, :, 1], cos, sin).to(qkv.dtype)
        v = qkv[:, :, 2]

        # Defensive no-op when the projection is already uniform; this also
        # protects the attention call from backend/autocast dtype promotion.
        q, k, v = q.to(v.dtype), k.to(v.dtype), v.to(v.dtype)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        new_kv = (k, v) if return_kv else None
        if kv_store is not None:
            attn = kv_store(q, k, v)
        else:
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            attn = self._attend(q, k, v, attn_mask)
        attn = attn.transpose(1, 2).reshape(batch, seq, -1)

        if self.adaLN:
            gate_msa = _expand_compact_modulation(gate_msa, cond_index)
            shift_mlp = _expand_compact_modulation(shift_mlp, cond_index)
            scale_mlp = _expand_compact_modulation(scale_mlp, cond_index)
            x = bias_dropout_add_scale(
                self.attn_out(attn), None, gate_msa, x_skip, self.dropout, self.training)
            gate_mlp = _expand_compact_modulation(gate_mlp, cond_index)
            x = bias_dropout_add_scale(
                self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)),
                None, gate_mlp, x, self.dropout, self.training)
        else:
            scale = torch.ones(1, device=x.device, dtype=x.dtype)
            x = bias_dropout_add_scale(
                self.attn_out(attn), None, scale, x_skip, self.dropout, self.training)
            x = bias_dropout_add_scale(
                self.mlp(self.norm2(x)), None, scale, x, self.dropout, self.training)
        return (x, new_kv) if return_kv else x


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of a diffusion time, then an MLP.

    Accepts `(B,)` or `(B, S)`; the sequence axis is flattened and restored so
    a packed row can carry one time per position.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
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

    def forward(self, t):
        shape = t.shape
        flat = t.reshape(-1)
        features = self.timestep_embedding(flat, self.frequency_embedding_size)
        # FSDP mixed precision casts the MLP parameters while the sinusoidal
        # construction intentionally computes in fp32. Match the projection
        # dtype at its boundary instead of relying on autocast being active.
        features = features.to(self.mlp[0].weight.dtype)
        emb = self.mlp(features)
        return emb.reshape(*shape, -1)


class EmbeddingLayer(nn.Module):
    """Token table, `(vocab, dim)`, kaiming-uniform."""

    def __init__(self, dim, vocab_dim):
        super().__init__()
        self.vocab_dim = vocab_dim
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        return self.embedding[x]


class FinalNorm(nn.Module):
    """Norm and adaLN-modulate, stopping short of the output projection.

    Kept separate so `fused_linear_duo_loss` can fuse that projection into the
    loss and never materialize full-vocabulary logits.
    """

    def __init__(self, hidden_size, cond_dim, adaLN):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.adaLN = adaLN
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def forward(self, x, c=None, cond_index=None):
        x = self.norm_final(x)
        if self.adaLN:
            shift, scale = _adaLN_chunk(self.adaLN_modulation(c), 2)
            shift = _expand_compact_modulation(shift, cond_index)
            scale = _expand_compact_modulation(scale, cond_index)
            x = modulate(x, shift, scale)
        return x


class DiagonalWrite(nn.Module):
    """Gated per-channel write of a fixed value into the recurrent stream.

    usdm-bench's, after Huang et al. 2026.

    `z` is the looped stream and `v` the value written into it once per visit:
    either the backbone's input embeddings or the state the head blocks handed
    the loop. Per channel this is one step of `z' = -rate * z + proj(v)` taken
    with a learned step size, so a channel is free to hold its state across a
    visit, decay it, or be overwritten by the input every time round -- which
    is what keeps a deep loop from drifting away from its own input.

    The rate and the step size are diagonal (one scalar per channel, not a
    matrix) so the arm costs one `dim x dim` projection and two vectors rather
    than a second block. Zero-initialized `proj` and a nearly shut gate start
    it at `0.993 * z`, close enough to the identity that it has to learn its
    way off the plain looped forward instead of perturbing it from step 0.

    `open_gate=True` is the initialization a noise-started state needs, and
    the one one-layer-deeper's Huginn submission uses: gate and rate at 0, so
    `delta = softplus(0) = 0.693` and `alpha = exp(-delta) = 0.5`, with `proj`
    a live projection. The closed default would write `0 * v` into pure noise
    and leave the input unreachable until `proj` crept off zero at a
    `delta = 0.0067` gradient scale.
    """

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
        """Rate and gate to their initial values; `proj` too when closed.

        An open write keeps `proj` as its caller initialized it -- the
        backbone re-runs its own linear scheme over it in `init_weights`.
        """
        self.log_rate.zero_()
        self.gate.fill_(0.0 if self.open_gate else self.CLOSED_GATE)
        if not self.open_gate:
            self.proj.weight.zero_()

    def forward(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        delta = F.softplus(self.gate)
        alpha = torch.exp(-delta * torch.exp(self.log_rate))
        return alpha * z + delta * self.proj(v)


class LoopholeNorm(nn.Module):
    """LDDM's latent pathway: `LayerNorm(latent)`, added to the noisy input.

    Loopholing (Jo et al., arXiv:2510.19304) feeds the previous denoising pass's
    last hidden state -- the blocks' output before the final norm, i.e. what
    the categorical draw throws away -- back into the next pass's input
    embeddings. `lddm/models/dit.py` does it with an affine `nn.LayerNorm` whose
    weight and bias start at zero, so a fresh model computes exactly the plain
    forward and the pathway has to be learned into use.

    This norm has a weight but NO bias, as Diffusion Gemma's self-conditioning
    module has none. With a bias, `LayerNorm(0)` is the bias, so "no latent"
    (zeros through the norm) and "no norm at all" differ once it trains; duo-titan
    mixed the two (training's latent-producing pass skipped the norm, the cached
    decode's first pass did not). Without one, `LayerNorm(0) == 0` exactly, and
    a missing latent adds nothing on every path.

    Normalized in the latent's dtype with autocast off and cast back to the
    embeddings' dtype, for the reasons `LayerNorm` above gives: an fp32 result
    added to bf16 embeddings would silently promote the whole noisy stream.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return F.layer_norm(
                latent, [self.dim], self.weight.to(latent.dtype), None, self.eps,
            )


class DiTBackbone(nn.Module):
    """Stack of DDiT blocks over an already-embedded, already-doubled row."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        n_layers: int,
        n_heads: int,
        cond_dim: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        adaLN: bool = True,
        rotary_base: int = 10_000,
        loop_layers: typing.Sequence[int] | None = None,
        train_max_loops: int = 1,
        inference_loops: int = 1,
        loop_seed: int = 1234,
        loop_iter_conditioning: bool = False,
        loop_input_injection: str | None = None,
        loop_state_init: str = "input",
        loophole: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.adaLN = adaLN

        self.tok_embeddings = EmbeddingLayer(hidden_size, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim) if adaLN else None
        self.rotary_emb = Rotary(hidden_size // n_heads, base=rotary_base)

        self.layers = nn.ModuleDict(
            {
                str(i): DDiTBlock(
                    hidden_size, n_heads, adaLN,
                    cond_dim=cond_dim, mlp_ratio=mlp_ratio, dropout=dropout,
                )
                for i in range(n_layers)
            }
        )
        self.norm = FinalNorm(hidden_size, cond_dim, adaLN)
        # Zero-initialized, so a fresh model predicts uniformly. Bias-free; the
        # call sites still thread `self.output.bias` (None) into the fused loss.
        self.output = nn.Linear(hidden_size, vocab_size, bias=False)
        self.output.weight.data.zero_()

        # Loopholing adds two vectors and so, like the recurrent-state arms
        # below, is a state dict change: a checkpoint does not cross it.
        self.loophole_norm = LoopholeNorm(hidden_size) if loophole else None

        # Plain looped depth is execution-only: no parameters, no buffers, and
        # no state dict entry, so `loop_layers` can be turned on or off across a
        # checkpoint boundary. `_loop_rng` lives on the CPU deliberately --
        # `.item()` on a device tensor would sync every forward, and every rank
        # has to draw the same S.
        #
        # The two recurrent-state arms below do add parameters, which is why
        # they are separately opt-in: turning either on is a state dict change
        # and a checkpoint does not cross it.
        self.loop_layers = None
        self.train_max_loops = 1
        self.inference_loops = 1
        self.last_num_loops = 1
        self._loop_rng = None
        self.loop_injection = None
        self.loop_state_init = "input"
        self.loop_map = None
        self.loop_write = None
        if loop_layers:
            self.loop_layers = validate_loop_spec(
                loop_layers, n_layers, train_max_loops, inference_loops,
                input_injection=loop_input_injection,
                state_init=loop_state_init,
            )
            self.loop_state_init = loop_state_init
            self.train_max_loops = int(train_max_loops)
            self.inference_loops = int(inference_loops)
            self._loop_rng = torch.Generator().manual_seed(int(loop_seed))
            self.loop_injection = loop_input_injection
            if loop_iter_conditioning:
                if not adaLN:
                    raise ValueError(
                        "loop_iter_conditioning needs adaLN: without it the "
                        "blocks take no conditioning to add the loop index to"
                    )
                # Sinusoidal rather than a lookup table, so sweeping
                # `inference_loops` past `train_max_loops` reads an embedding
                # the model can extrapolate instead of an untrained row.
                self.loop_map = TimestepEmbedder(cond_dim)
                self.loop_map.mlp[-1].weight.data.zero_()
                self.loop_map.mlp[-1].bias.data.zero_()
            if loop_input_injection is not None:
                self.loop_write = DiagonalWrite(
                    hidden_size, open_gate=loop_state_init == "noise"
                )

    @torch._dynamo.disable
    def _num_loops(self) -> int:
        """S for this forward: uniform on 1..train_max_loops, fixed at eval.

        Held outside the dynamo graph. The backbone is compiled whole, and S
        decides how many times the loop body is unrolled into it, so the draw
        has to stay in eager Python: traced, it would be frozen into whichever
        graph was compiled first and the loop count would stop varying. The
        `.item()` here forces that break anyway, but relying on it would make
        this depend on where dynamo happens to give up.
        """
        if self.loop_layers is None:
            return 1
        if not self.training:
            return self.inference_loops
        return int(
            torch.randint(
                1, self.train_max_loops + 1, (), generator=self._loop_rng
            ).item()
        )

    def reseed_loops(self, seed: int) -> None:
        """Restart the loop-count stream at `seed`.

        `_loop_rng` is not checkpointed, so on its own the S sequence of a
        resumed run would restart from `loop_seed`. The trainer instead calls
        this at the top of every step with a seed derived from (run seed,
        step) -- identical on every rank -- which makes S a pure function of
        (seed, step, microbatch) and a resume exact without extra state.
        """
        if self._loop_rng is not None:
            self._loop_rng.manual_seed(int(seed))

    def conditioning(self, sigma: torch.Tensor | None):
        """Embed sigma. The nonlinearity is applied inside `forward`.

        It has to be: per-iteration loop conditioning is an offset added to
        this embedding *before* the activation, and a pre-activated `cond`
        could not carry it. Every caller hands the result straight to
        `forward`, so the split is invisible from outside.
        """
        if not self.adaLN:
            return None
        return self.sigma_map(sigma)

    def _schedule(
        self, n_loops: int | None = None
    ) -> tuple[list[tuple[int, int | None]], int]:
        """Execution order as `(layer index, loop iteration)` pairs, and S.

        The iteration is None outside the looped body and 0..S-1 inside it; it
        is what selects the per-iteration conditioning and marks where the
        input write lands. One call site builds both paths: the unlooped
        schedule is every block once, so a change to how a block is invoked
        cannot land on one path and miss the other.

        `n_loops` pins S instead of drawing it. Loopholing's two passes over one
        microbatch pass the same S, so the latent comes from the model the loss
        is then taken on -- as at decode time, where every pass runs at
        `loop_inference_loops`.
        """
        if self.loop_layers is None:
            return [(i, None) for i in range(len(self.layers))], 1
        loop_start = self.loop_layers[0]
        loop_end = self.loop_layers[-1] + 1
        if n_loops is None:
            n_loops = self._num_loops()
        self.last_num_loops = n_loops
        # head once, body S times, tail once
        schedule = (
            [(i, None) for i in range(loop_start)]
            + [
                (i, n)
                for n in range(n_loops)
                for i in range(loop_start, loop_end)
            ]
            + [(i, None) for i in range(loop_end, len(self.layers))]
        )
        return schedule, n_loops

    def _loop_conditioning(self, cond: torch.Tensor | None, n_loops: int):
        """Conditioning per loop iteration, stacked on a leading axis.

        The loop index goes through the same nonlinearity as sigma, so a block
        can tell its first visit from its eighth. Embedded once for all S
        rather than once per visit, and `cond` is compact -- one entry for the
        clean stream plus one per diffusion block, not one per token -- so the
        whole stack costs less than a single block's adaLN projection.
        """
        if self.loop_map is None or cond is None:
            return None
        index = torch.arange(n_loops, device=cond.device, dtype=torch.float32)
        offsets = self.loop_map(index)
        shape = (n_loops,) + (1,) * (cond.ndim - 1) + (offsets.shape[-1],)
        return F.silu(cond.unsqueeze(0) + offsets.view(shape))

    def add_latent(self, hidden: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """`hidden + LoopholeNorm(latent)`: LDDM's input-side loophole."""
        if self.loophole_norm is None:
            raise RuntimeError("add_latent needs a backbone built with loophole=True")
        return hidden + self.loophole_norm(latent).to(hidden.dtype)

    def forward(
        self, hidden, positions, cond, attn_mask, cond_index=None,
        past_kvs=None, collect_kvs=False, return_latent=False, n_loops=None,
        kv_stores=None, loop_noise=None,
    ):
        """`hidden`: `(B, S, D)` embeddings. `positions`: `(B, S)`.

        `return_latent` also returns the last block's output before the final
        norm -- LDDM's latent, the state loopholing carries to the next pass.
        It is appended last, after the KV list when `collect_kvs` is set.
        `n_loops` pins the loop count for this call (see `_schedule`).

        `past_kvs` and `collect_kvs` are indexed by position in the execution
        *schedule*, not by layer id: a looped body layer runs on a different
        hidden state each time round, so its keys differ per iteration and one
        slot per layer would alias them together. `kv_stores` (the decode
        engine's in-place cache, see `DDiTBlock.forward`) is indexed the same
        way and replaces both, along with `attn_mask`.
        """
        rotary_cos_sin = self.rotary_emb(positions, dtype=hidden.dtype)
        schedule, n_loops = self._schedule(n_loops)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, n_loops)

        # `embed` writes the row the backbone was handed; `prelude` writes the
        # state the head blocks produced, which is only in hand once they have
        # run -- so it is captured at the first visit rather than up front.
        write_src = hidden if self.loop_injection == "embed" else None

        def enter(hidden, index, iteration):
            """This step's conditioning, and the input write at a loop entry."""
            nonlocal write_src
            if iteration is None:
                return hidden, base_cond
            if self.loop_write is not None and index == self.loop_layers[0]:
                if write_src is None:
                    write_src = hidden
                if iteration == 0 and self.loop_state_init == "noise":
                    # Huginn's s_0: fresh N(0, I/d), redrawn every forward and
                    # independent of the input, which from here on reaches the
                    # core only through the write below.
                    hidden = (
                        loop_noise
                        if loop_noise is not None
                        else torch.randn_like(hidden) * self.hidden_size ** -0.5
                    )
                hidden = self.loop_write(hidden, write_src)
            return hidden, base_cond if loop_conds is None else loop_conds[iteration]

        if kv_stores is not None:
            for step, (index, iteration) in enumerate(schedule):
                hidden, c = enter(hidden, index, iteration)
                hidden = self.layers[str(index)](
                    hidden, rotary_cos_sin, c=c, cond_index=cond_index,
                    kv_store=kv_stores[step],
                )
            out = self.norm(hidden, base_cond, cond_index)
            return (out, hidden) if return_latent else out

        # The uncached path calls a block with exactly the arguments it did
        # before the cache existed. Keeping it literally unchanged is what makes
        # "training is unaffected" checkable rather than asserted -- it also
        # keeps the compiled graph free of the two new kwargs.
        if past_kvs is None and not collect_kvs:
            for index, iteration in schedule:
                hidden, c = enter(hidden, index, iteration)
                hidden = self.layers[str(index)](
                    hidden, rotary_cos_sin, c=c, attn_mask=attn_mask,
                    cond_index=cond_index,
                )
            out = self.norm(hidden, base_cond, cond_index)
            return (out, hidden) if return_latent else out

        new_kvs = [] if collect_kvs else None
        for step, (index, iteration) in enumerate(schedule):
            hidden, c = enter(hidden, index, iteration)
            out = self.layers[str(index)](
                hidden, rotary_cos_sin, c=c, attn_mask=attn_mask,
                cond_index=cond_index,
                past_kv=None if past_kvs is None else past_kvs[step],
                return_kv=collect_kvs,
            )
            if collect_kvs:
                hidden, kv = out
                new_kvs.append(kv)
            else:
                hidden = out
        out = self.norm(hidden, base_cond, cond_index)
        result = (out,)
        if collect_kvs:
            result += (new_kvs,)
        if return_latent:
            result += (hidden,)
        return result if len(result) > 1 else out

    @staticmethod
    def _init_linear(module: nn.Linear) -> None:
        """Xavier-uniform weight, zero bias."""
        with torch.no_grad():
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def init_weights(self, buffer_device=None):
        """Re-run the initializers FSDP's meta-device path skips.

        Every zero-init in `__init__` (adaLN, `loop_map`'s last layer,
        `loophole_norm`, `output`) is repeated here, or a model built on the
        meta device starts from garbage in exactly those tensors.
        """
        del buffer_device
        with torch.no_grad():
            nn.init.kaiming_uniform_(
                self.tok_embeddings.embedding, a=math.sqrt(5)
            )
            inv_freq = 1.0 / (
                # The configured base, not a literal: this rebuild is what a
                # meta-device model actually trains with.
                self.rotary_emb.inv_freq.new_tensor(float(self.rotary_emb.base))
                ** (
                    torch.arange(
                        0, self.rotary_emb.inv_freq.numel() * 2, 2,
                        device=self.rotary_emb.inv_freq.device,
                    ).float()
                    / (self.rotary_emb.inv_freq.numel() * 2)
                )
            )
            self.rotary_emb.inv_freq.copy_(inv_freq)
            for block in self.layers.values():
                self._init_linear(block.attn_qkv)
                self._init_linear(block.attn_out)
                block.norm1.weight.fill_(1.0)
                block.norm2.weight.fill_(1.0)
                for module in block.mlp.modules():
                    if isinstance(module, nn.Linear):
                        self._init_linear(module)
                if block.adaLN:
                    block.adaLN_modulation.weight.zero_()
                    block.adaLN_modulation.bias.zero_()
            if self.sigma_map is not None:
                for module in self.sigma_map.mlp:
                    if isinstance(module, nn.Linear):
                        self._init_linear(module)
            if self.loop_map is not None:
                for module in self.loop_map.mlp:
                    if isinstance(module, nn.Linear):
                        self._init_linear(module)
                # Zeroed last, like every other adaLN input: the loop index
                # contributes nothing until training moves it off zero, so
                # step 0 is the plain looped forward exactly.
                self.loop_map.mlp[-1].weight.zero_()
                self.loop_map.mlp[-1].bias.zero_()
            if self.loop_write is not None:
                if self.loop_write.open_gate:
                    self._init_linear(self.loop_write.proj)
                self.loop_write.reset_gate()
            if self.loophole_norm is not None:
                # Zero weight, as in LDDM: step 0 is the plain forward.
                self.loophole_norm.weight.zero_()
            self.norm.norm_final.weight.fill_(1.0)
            if self.norm.adaLN:
                self.norm.adaLN_modulation.weight.zero_()
                self.norm.adaLN_modulation.bias.zero_()
            self.output.weight.zero_()
