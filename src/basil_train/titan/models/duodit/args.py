from dataclasses import dataclass, field

import torch.nn as nn

from basil_train.duo.dit import expected_executed_layers, validate_loop_spec
from basil_train.duo.mask import attention_pairs
from basil_train.titan.config import JobConfig
from basil_train.titan.protocols.model import BaseModelArgs
from basil_train.titan.tools.logging import logger


@dataclass
class DuoDiTModelArgs(BaseModelArgs):
    """DiT under uniform-state (DUO) block diffusion on packed rows.

    Fields fall in three groups:

      * architecture -- `dim`, `n_layers`, `n_heads`, `cond_dim`, `mlp_ratio`,
        and the default `loop_layers` -- comes from the flavor, never from the
        TOML: a checkpoint does not survive a change to any of them, and a
        TOML override would let training and evaluation disagree silently.
      * `vocab_size` and `pad_token_id` come from the tokenizer.
      * the loop, loophole, mask and diffusion fields are copied from the
        `[loop]`, `[diffusion]` and `[data]` sections by `update_from_config`.

    The geometry defaults describe a small model; the flavors in
    `duodit_args` set the real ones.
    """

    # ---- architecture (flavor) ----
    vocab_size: int = 65536
    dim: int = 768
    n_layers: int = 4
    n_heads: int = 12
    cond_dim: int = 128
    mlp_ratio: int = 4
    dropout: float = 0.0
    adaLN: bool = True
    rotary_base: int = 10_000
    max_seq_len: int = 8192
    pad_token_id: int = 1

    # ---- attention ----
    use_flex_attention: bool = True
    flex_attention_block_size: int = 128
    compile_flex_mask: bool = True
    causal_x0: bool = False
    causal_xt: bool = False

    # ---- diffusion ----
    block_size: int = 32
    noise_schedule: str = "log-linear"
    noise_eps: float = 1e-3
    sampling_eps: float = 1e-3
    antithetic_sampling: bool = True
    # Original Duo's sampling.use_float64=true: keep the BF16 model forward,
    # but promote the predicted x0 distribution before posterior arithmetic.
    sampling_use_float64: bool = True
    loss_reduction: str = "token"

    # Prompt framing, read by inference (`DuoInference`) rather than the model:
    # the data loader pads the prompt itself. See `Data.align_prompt_to_block`.
    align_prompt_to_block: bool = False

    # ---- loopholing (LDDM, arXiv:2510.19304); see `Diffusion.loophole` ----
    loophole: bool = True
    loophole_self_cond_rate: float = 0.9

    # ---- looped depth ----
    loop_layers: list[int] = field(default_factory=lambda: [1, 2])
    """Contiguous physical blocks revisited S times; empty disables looping."""
    loop_train_max_loops: int = 4
    loop_inference_loops: int = 4
    loop_seed: int = 1234
    """Seed of the private CPU generator S is drawn from (`debug.seed` in a
    run), identical on every rank."""

    loop_iter_conditioning: bool = False
    """Give every loop visit its own adaLN condition. Adds a timestep embedder
    on the loop index, so it is a state dict change; needs adaLN."""

    loop_input_injection: str | None = "prelude"
    """Write the loop's input back into the stream at every visit: 'embed' for
    the token embeddings, 'prelude' for the state the head blocks produced.
    None disables it. Adds a `DiagonalWrite`, so it is a state dict change."""

    loop_state_init: str = "noise"
    """Where the recurrent state starts: 'input' enters the loop with the head
    blocks' output, 'noise' with fresh N(0, I/d) that reaches the input only
    through the write. Needs `loop_input_injection`. Adds no
    parameters -- so no checkpoint records it, and eval must restate it."""

    def update_from_config(self, job_config: JobConfig, **kwargs) -> None:
        """Copy the run-level fields; the flavor keeps the architecture.

        `vocab_size` and `pad_token_id` are passed in from the tokenizer
        (`kwargs`), not read from the TOML.
        """
        for name in ("vocab_size", "pad_token_id"):
            if name in kwargs:
                setattr(self, name, int(kwargs[name]))
        seq_len = job_config.training.seq_len
        if seq_len > self.max_seq_len:
            logger.warning(
                f"training.seq_len ({seq_len}) exceeds max_seq_len "
                f"({self.max_seq_len}); raising it"
            )
            self.max_seq_len = seq_len

        self.rotary_base = int(job_config.model.rotary_base)

        diffusion = job_config.diffusion
        for name in (
            "block_size", "noise_schedule", "noise_eps", "sampling_eps",
            "antithetic_sampling", "sampling_use_float64", "loss_reduction",
            "causal_x0", "causal_xt", "use_flex_attention",
            "flex_attention_block_size", "compile_flex_mask", "loophole",
            "loophole_self_cond_rate",
        ):
            setattr(self, name, getattr(diffusion, name))
        self.align_prompt_to_block = job_config.data.align_prompt_to_block

        loop = job_config.loop
        if loop.layers is not None:
            self.loop_layers = [int(index) for index in loop.layers]
        self.loop_train_max_loops = loop.train_max_loops
        self.loop_inference_loops = loop.inference_loops
        self.loop_input_injection = (
            None if loop.input_injection == "none" else loop.input_injection
        )
        self.loop_state_init = loop.state_init
        self.loop_iter_conditioning = loop.iter_conditioning
        if not self.loop_layers:
            # `layers = []` is the one switch for a dense model: the arms below
            # live inside the loop body and mean nothing without one.
            self.loop_input_injection = None
            self.loop_state_init = "input"
            self.loop_iter_conditioning = False
        self.loop_seed = int(job_config.debug.seed)
        self.validate()

    def validate(self) -> None:
        if self.loss_reduction not in ("document", "token"):
            raise ValueError(
                f"loss_reduction must be 'document' or 'token', got "
                f"{self.loss_reduction!r}"
            )
        if self.dim % self.n_heads:
            raise ValueError(f"dim {self.dim} not divisible by n_heads {self.n_heads}")
        if self.max_seq_len % self.block_size != 0:
            raise ValueError(
                f"max_seq_len ({self.max_seq_len}) must be a multiple of "
                f"block_size ({self.block_size}); the packer relies on document "
                "starts landing on the block grid"
            )
        if not 0.0 <= self.loophole_self_cond_rate <= 1.0:
            raise ValueError(
                "loophole_self_cond_rate must lie in [0, 1], got "
                f"{self.loophole_self_cond_rate}"
            )
        if self.loop_layers:
            validate_loop_spec(
                self.loop_layers, self.n_layers, self.loop_train_max_loops,
                self.loop_inference_loops,
                input_injection=self.loop_input_injection,
                state_init=self.loop_state_init,
            )
        elif (
            self.loop_iter_conditioning or self.loop_input_injection
            or self.loop_state_init != "input"
        ):
            # Both arms live entirely inside the loop body, so without one they
            # would add parameters that never run. Say so rather than train a
            # model whose state dict does not match its forward.
            raise ValueError(
                "loop_iter_conditioning, loop_input_injection and "
                "loop_state_init = 'noise' need loop_layers; there is no loop "
                "for them to act on"
            )

    def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
        """Params, and a dense forward+backward FLOPs estimate per input token.

        MFU does not read this: `build_flops_counter` bills each microbatch's
        attention by the pairs its mask actually admits. This stays the dense
        figure -- every query against every key of the doubled row -- as the
        per-token number printed at startup and the fallback for a batch that
        carries no `doc_ids`.
        """
        nparams, token, attention = self._flop_terms(model, seq_len)
        return nparams, int(token + attention)

    def build_flops_counter(self, model: nn.Module, seq_len: int):
        """`doc_ids -> FLOPs` for one microbatch, with attention billed exactly.

        The dense estimate charges attention over all `(2L)^2` pairs of the
        doubled row. The block-diffusion mask admits about a quarter of them,
        and on a packed row the document conjunct removes nearly all of the
        rest; FlexAttention skips those tiles, so the dense figure overstated
        attention -- which is most of the estimate at long rows -- by one to
        two orders of magnitude, and MFU read above 100%. The per-token terms
        are unchanged; attention is `duo.mask.attention_pairs` for this batch
        times 12 FLOPs per pair per unit of width per executed layer (QK^T and
        PV at 2 each forward, and twice that backward), plus 4 more for the
        loophole's forward-only first pass.

        UNDER LOOPED DEPTH both halves are billed on the same basis: the
        per-token terms through `_flop_terms`' `revisited`, and attention
        through `executed`, each the EXPECTED number of blocks run over the
        uniform S. Every visit of a looped block attends under the same mask
        as the unlooped block would, so a looped and a dense model that
        execute the same number of blocks pay the same per pair -- which is
        what makes a FLOP-matched pair comparable on this bill.

        It is the expectation and not the draw: the bill is struck here, at
        data-loading time on the CPU `doc_ids`, and S is drawn inside the
        forward that has not run yet. The expectation is unbiased -- S comes
        from a uniform private generator -- so the cumulative count converges
        on the realized one; what it gives up is per-window exactness, since a
        log window whose draws ran deep reports a lower MFU than one that ran
        shallow. At U{1..4} and 80 microbatches per window that is about
        +-3.6% of MFU, zero-mean.

        It counts useful FLOPs: the kernel works in tiles, so a partially
        admitted tile does slightly more work than is billed.
        """
        _, token, _ = self._flop_terms(model, seq_len)
        executed = expected_executed_layers(
            self.n_layers, self.loop_layers, self.loop_train_max_loops
        )
        per_pair = (12 + (4 if self.loophole else 0)) * self.dim * executed
        block_size, causal_x0, causal_xt = (
            self.block_size, self.causal_x0, self.causal_xt
        )

        def count(doc_ids) -> int:
            pairs = attention_pairs(doc_ids, block_size, causal_x0, causal_xt)
            return int(token * doc_ids.numel() + per_pair * pairs)

        return count

    def _flop_terms(self, model: nn.Module, seq_len: int) -> tuple[int, float, float]:
        """Params, per-token FLOPs without attention, dense attention per token.

        `tps` counts the loader's tokens -- `labels.numel()`, one per position of
        the undoubled row -- so this has to be per *input* token to match. The
        transformer, though, runs on the doubled `[x0; xt]` row, which is twice
        that length. Every weight is billed at the usual 6 FLOPs per parameter
        per token it sees, so what matters is how many times each group runs per
        input token, and the three groups differ:

          * blocks and the final norm run over every position of the doubled
            row: two row tokens per input token.
          * the vocabulary projection runs on the noisy half only: one stream.
          * the adaLN projections and the timestep MLP consume *conditioning*,
            not tokens. `c` holds one clean entry plus one per noisy block and
            `_expand_compact_modulation` broadcasts after the linear, so they run
            1 + n_blocks times per row, not once per position. At block_size 32
            in a 1024 row that is 33 entries against 2048 positions.

        Attention is quadratic in the doubled length: 12 * L * dim per layer is
        the forward+backward cost per *row* token, so per input token it is twice
        that.

        This stays a dense estimate: it ignores what the block mask lets the
        kernel skip, so MFU computed from it is a floor. Padding is billed too,
        matching how `tps` counts it.

        Under looped depth the parameter count is unchanged but the executed
        depth is not, so the block contribution scales by the *expected* number
        of blocks executed -- an average over the uniform S, not any one step's.
        The recurrent-state arms are billed on the same expectation but on
        their own schedules: `loop_write` runs once per visit over the whole
        doubled row, so it scales by the mean S rather than by the block
        ratio, and `loop_map` is conditioning arithmetic on S entries, which
        the `cond` term already charges at well under a token's worth.

        Two details are easy to get wrong. Attention is quadratic in the row,
        so doubling it costs 4x per input token, not the 2x that the per-token
        terms pay. And the vocabulary projection runs on the noisy stream only,
        so it must not be doubled with the rest of the parameters.

        Under `loophole` every backbone term is billed a third more, for the
        no-grad first pass that produces the latent.
        """
        # One conditioning entry for the clean stream plus one per noisy
        # diffusion block, matching how `DuoDiT.forward` builds `c`.
        n_cond = 1 + (seq_len + self.block_size - 1) // self.block_size

        def group(name: str) -> str:
            if "tok_embeddings" in name:
                return "embedding"  # a lookup, not a matmul
            if ".output." in name:
                return "unembedding"
            if "loop_write" in name:
                return "loop_write"
            if (
                "adaLN_modulation" in name
                or "sigma_map" in name
                or "loop_map" in name
            ):
                return "cond"
            return "token"

        totals = {
            "embedding": 0, "unembedding": 0, "cond": 0, "token": 0,
            "loop_write": 0,
        }
        looped = {"cond": 0, "token": 0}
        for name, param in model.named_parameters():
            key = group(name)
            totals[key] += param.numel()
            if ".layers." in name and key in looped:
                looped[key] += param.numel()

        executed = expected_executed_layers(
            self.n_layers, self.loop_layers, self.loop_train_max_loops
        )
        loop_scale = executed / self.n_layers

        def revisited(key: str) -> float:
            """Params inside blocks are seen `executed` times; the rest once."""
            return (totals[key] - looped[key]) + looped[key] * loop_scale

        mean_loops = (
            (self.loop_train_max_loops + 1) / 2 if self.loop_layers else 1.0
        )
        backbone = (
            6 * revisited("token") * 2
            + 6 * revisited("cond") * n_cond / seq_len
            + 6 * totals["loop_write"] * 2 * mean_loops
        )
        attention = 24 * executed * self.dim * (2 * seq_len)
        # Loopholing's latent comes from a no-grad backbone forward over the
        # same doubled row, run every step (see `Diffusion.loophole`): forward
        # only, so a third of the backbone's forward+backward. It stops at the
        # final norm and projects nothing, so the head is not billed.
        if self.loophole:
            backbone += backbone / 3
            attention += attention / 3
        # One vocabulary projection, for the noisy stream's DUO loss.
        token = backbone + 6 * totals["unembedding"]
        nparams = sum(p.numel() for p in model.parameters())
        return nparams, token, attention
