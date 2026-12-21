"""Single-process inference over a trained DuoDiT checkpoint.

`DuoDiT.forward` fuses the output projection into the DUO ELBO and requires
`labels`, so there is no logits path in the training model. This module rebuilds
the forward by hand -- same doubled `[x0; xt]` row, same compact conditioning,
same block mask -- and stops at the hidden states, so a sampler can project
only the slice it needs instead of a (B, L, 65536) tensor.

Block-diffusion decoding is exact under either clean-stream mask: `xt` block
`b` sees only `x0` blocks strictly before it, and the cache only ever holds
complete blocks, so a block-causal `x0` query reaches only blocks entirely in
the cache.

Unlike the duo core this module imports the trainer's model and config
classes -- lazily, inside `load_model` / `load_run_config` -- because loading
a run means rebuilding it exactly as the trainer did.
"""

import json
import os

import torch

from basil_train.duo.checkpoint import model_args_from_config, restore_model
from basil_train.duo.data.formatting import ChatTokenizer
from basil_train.duo.mask import build_dense_mask
from basil_train.duo.noise import build_noise


def load_run_config(path: str | list[str]):
    """The run's resolved job config.

    `path` is the run's dump folder (holding the `config.json` the trainer
    writes), that `config.json`, or the run's TOML file(s) in merge order.
    """
    from basil_train.titan.config import ConfigManager, JobConfig

    paths = [path] if isinstance(path, str) else list(path)
    if len(paths) == 1 and not paths[0].endswith(".toml"):
        target = paths[0]
        if os.path.isdir(target):
            target = os.path.join(target, "config.json")
        with open(target) as f:
            return ConfigManager()._dict_to_dataclass(JobConfig, json.load(f))
    args = []
    for p in paths:
        args += ["--job.config_file", p]
    return ConfigManager().parse_args(args)


def load_tokenizer(config) -> ChatTokenizer:
    """The run's tokenizer and template tokens (`[model]`, `[tokenizer.special]`)."""
    return ChatTokenizer(config.model.tokenizer_path, vars(config.tokenizer.special))


def load_model(
    checkpoint: str,
    config,
    *,
    tokenizer: ChatTokenizer | None = None,
    step: str | int = "last",
    device: torch.device | str = "cuda",
    weights: str = "raw",
    **overrides,
):
    """Build the run's DuoDiT and load a checkpoint into it.

    `config` is the run's resolved config (`load_run_config`), which supplies
    what a checkpoint does not record: block size, masks, the loop settings
    (`loop_state_init` adds no parameters, so nothing else could restate it)
    and prompt alignment. `weights` is "raw" or "ema". Returns
    `(model, resolved_step_folder)`; the model is fp32 and runs under bf16
    autocast, as training did.
    """
    from basil_train.titan.models.duodit import DuoDiT, duodit_args

    tokenizer = tokenizer or load_tokenizer(config)
    args = model_args_from_config(
        duodit_args, config, vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_id, overrides=overrides,
    )
    # One document per row: the packed block mask degenerates to the
    # doc_ids=None dense form, which is batch-independent and built once.
    args.use_flex_attention = False
    return restore_model(DuoDiT(args), checkpoint, step, device, weights=weights)


class X0KVCache:
    """Keys and values of the clean stream, one slot per schedule step.

    One slot per schedule step, not per layer: a looped layer runs on a
    different state at each visit, so one slot per layer would alias them.
    Slots are appended to, never rewritten: `x0` attention only reaches
    backwards, so committing a block leaves every earlier key valid.
    """

    __slots__ = ("slots", "length")

    def __init__(self):
        self.slots: list[list[torch.Tensor]] | None = None
        self.length = 0

    def past(self):
        return None if self.slots is None else [tuple(s) for s in self.slots]

    def extend(self, new_kvs, count: int):
        if self.slots is None:
            self.slots = [[k, v] for k, v in new_kvs]
        else:
            if len(new_kvs) != len(self.slots):
                raise ValueError(
                    f"schedule changed under the cache: {len(self.slots)} slots, "
                    f"{len(new_kvs)} new"
                )
            for slot, (k, v) in zip(self.slots, new_kvs):
                slot[0] = torch.cat([slot[0], k], dim=2)
                slot[1] = torch.cat([slot[1], v], dim=2)
        self.length += count

    def select(self, indices: torch.Tensor) -> "X0KVCache":
        """The same prefix cache for a subset of batch rows (finished rows
        are dropped at block boundaries)."""
        selected = X0KVCache()
        selected.length = self.length
        if self.slots is not None:
            selected.slots = [
                [key.index_select(0, indices), value.index_select(0, indices)]
                for key, value in self.slots
            ]
        return selected


class DuoInference:
    """Hidden states, logits and prompt encoding for one checkpoint."""

    def __init__(
        self,
        model,
        tokenizer: ChatTokenizer,
        *,
        device: torch.device | str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.args = model.model_args
        self.seq_len = self.args.max_seq_len
        self.block_size = self.args.block_size
        self.n_blocks = self.seq_len // self.block_size
        self.vocab_size = self.args.vocab_size
        # The answer ends at the template's `<|im_end|>`.
        self.stop_id = tokenizer.ids["im_end"]
        self.pad_id = self.args.pad_token_id
        # The run's `align_prompt_to_block`: prompts are left-padded to the
        # block grid exactly as the data loader padded them.
        self.align_block = (
            self.block_size if self.args.align_prompt_to_block else None
        )
        # Loopholing: the samplers thread a latent between a block's passes
        # only when the checkpoint was trained with one.
        self.loophole = model.backbone.loophole_norm is not None
        self.noise = build_noise(self.args.noise_schedule, self.args.noise_eps)
        self._mask_cache: torch.Tensor | None = None
        self._positions = (
            torch.arange(self.seq_len, device=self.device).repeat(2).unsqueeze(0)
        )
        self._cond_index = torch.cat([
            torch.zeros(self.seq_len, dtype=torch.long, device=self.device),
            torch.arange(self.seq_len, device=self.device) // self.block_size + 1,
        ]).unsqueeze(0)

    # ---- prompt / text ----

    def decode(self, token_ids) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True)

    def build_prompt(self, prompt: str, reserve: int, think: bool = True) -> list[int]:
        """The prompt in think or no-think mode, laid out exactly as a training
        row of that mode (`ChatTokenizer.generation_prompt`, shared with the
        SFT formatter):

            think     [pad]<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n
                                                   (the model generates <think> and the reasoning)
            no-think  [pad]<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n
                      <think>\\n\\n</think>\\n\\n    (the model generates the answer)

        The pad aligns the target to the block grid if the run trained aligned.
        The prompt text is left-truncated so that `reserve` positions stay free
        for the answer.
        """
        tok, ids = self.tokenizer, self.tokenizer.ids
        tail = 0 if think else len(tok.no_think_prefill())
        # Exactly the training encoding when the prompt fits.
        context = tok.prompt_ids(prompt)
        room = self.align_block - 1 if self.align_block else 0
        if len(context) + tail + room + reserve <= self.seq_len:
            return tok.generation_prompt(context, think, self.align_block)
        # Too long: keep the tail of the prompt (the question is at the end).
        # Its tokens are encoded apart from the "user\\n" header here, which can
        # differ from the joint encoding at the join -- only on this path.
        text = tok.encode_text(prompt)
        overhead = len(tok.prompt_ids("")) + tail
        budget = self.seq_len - reserve - overhead - room
        if budget < 1:
            raise ValueError(
                f"reserve={reserve} leaves no room for a prompt in {self.seq_len} positions"
            )
        text = text[-budget:]
        context = (
            [ids["im_start"]] + tok.encode_text("user\n") + text
            + [ids["im_end"]] + tok.encode_text("\n")
            + [ids["im_start"]] + tok.encode_text("assistant\n")
        )
        return tok.generation_prompt(context, think, self.align_block)

    # ---- forward ----

    def _mask(self, batch: int) -> torch.Tensor:
        if self._mask_cache is None:
            self._mask_cache = build_dense_mask(
                seq_len=self.seq_len,
                block_size=self.block_size,
                batch_size=1,
                device=self.device,
                causal_x0=self.args.causal_x0,
                causal_xt=self.args.causal_xt,
                doc_ids=None,
            )
        total = 2 * self.seq_len
        return self._mask_cache.expand(batch, 1, total, total)

    def hidden(
        self, x0: torch.Tensor, xt: torch.Tensor, alpha_blocks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(h_x0, h_xt)`, each `(B, L, D)`: the dense, self-conditioned
        forward validation runs. `alpha_blocks` is `(B, n_blocks)`."""
        batch, length = x0.shape
        if length != self.seq_len:
            raise ValueError(f"row must be {self.seq_len} wide, got {length}")
        backbone = self.model.backbone
        sigma = torch.cat([
            alpha_blocks.new_zeros((batch, 1)),
            -torch.log(alpha_blocks.clamp(min=1e-12)),
        ], dim=1)
        # The whole forward sits under autocast because training's did.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = torch.cat(
                [backbone.tok_embeddings(x0), backbone.tok_embeddings(xt)], dim=1
            )
            call = dict(
                positions=self._positions.expand(batch, -1),
                cond=backbone.conditioning(sigma),
                attn_mask=self._mask(batch),
                cond_index=self._cond_index.expand(batch, -1),
            )
            if backbone.loophole_norm is not None:
                # Self-conditioned exactly as `DuoDiT._loophole` is in eval: a
                # latent-free pass, then the pass that reads its latent.
                _, latent = backbone(hidden, **call, return_latent=True)
                noisy = backbone.add_latent(
                    hidden[:, self.seq_len:], latent[:, self.seq_len:]
                )
                hidden = torch.cat([hidden[:, : self.seq_len], noisy], dim=1)
            hidden = backbone(hidden, **call)
        return hidden[:, : self.seq_len], hidden[:, self.seq_len :]

    def logits(self, hidden_slice: torch.Tensor) -> torch.Tensor:
        """Project in the autocast dtype, as original Duo does; the samplers
        promote the x0 distribution to fp64 for posterior arithmetic."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.output(hidden_slice)

    # ---- cached block decode ----

    def _cond_tokens(self, sigma_value, batch: int, length: int):
        """Per-token conditioning for one compact entry, expanded to `length`.

        `dit._expand_compact_modulation` reconstructs token shape from the
        layout of a full doubled row, which a cached call does not pass; handing
        the block its conditioning already at token shape (and
        `cond_index=None`) sidesteps that.
        """
        backbone = self.model.backbone
        sigma = torch.as_tensor(sigma_value, device=self.device)
        if sigma.ndim == 0:
            sigma = sigma.expand(batch).unsqueeze(1)
        elif sigma.shape == (batch,):
            sigma = sigma.unsqueeze(1)
        elif sigma.shape != (batch, 1):
            raise ValueError(
                f"sigma must be scalar, ({batch},), or ({batch}, 1); "
                f"got {tuple(sigma.shape)}"
            )
        cond = backbone.conditioning(sigma)
        return None if cond is None else cond.expand(-1, length, -1)

    @torch.no_grad()
    def extend_x0_cache(self, x0: torch.Tensor, upto: int, cache: X0KVCache):
        """Grow the clean stream's cached keys/values out to position `upto`.

        Sound because no mask term admits an `x0` query against an `xt` key,
        and the clean stream's conditioning is pinned at sigma zero: an `x0`
        key is a pure function of committed content, computed once per block
        rather than once per denoising step.
        """
        start = cache.length
        if upto <= start:
            return
        backbone = self.model.backbone
        batch = x0.shape[0]
        rows = torch.arange(start, upto, device=self.device)
        keys = torch.arange(upto, device=self.device)
        if self.args.causal_x0:
            mask = rows[:, None] >= keys[None, :]
        else:
            mask = (rows[:, None] // self.block_size) >= (
                keys[None, :] // self.block_size
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(x0[:, start:upto])
            _, new_kvs = backbone(
                hidden,
                rows.unsqueeze(0).expand(batch, -1),
                self._cond_tokens(0.0, batch, upto - start),
                mask[None, None],
                cond_index=None,
                past_kvs=cache.past(),
                collect_kvs=True,
            )
        cache.extend(new_kvs, upto - start)

    @torch.no_grad()
    def block_hidden(
        self,
        xt_block: torch.Tensor,
        block_index: int,
        alpha_t: torch.Tensor,
        cache: X0KVCache,
        *,
        latent: torch.Tensor | None = None,
        return_latent: bool = False,
    ):
        """Hidden states for one noised block, reading `x0` from the cache.

        Only the live block's `block_size` queries run, against
        `[cache ; own keys]`. Under loopholing `latent` is the previous pass's
        latent for this block (`None` on a block's first pass, which adds
        nothing, as in training) and `return_latent` also returns this pass's.
        """
        backbone = self.model.backbone
        batch, length = xt_block.shape
        lo = block_index * self.block_size
        if cache.length != lo:
            raise ValueError(
                f"cache holds {cache.length} clean positions, block "
                f"{block_index} needs exactly {lo}"
            )
        mask = None
        if self.args.causal_xt:
            within = torch.arange(length, device=self.device)
            block_mask = within[:, None] >= within[None, :]
            if lo:
                prefix = torch.ones(length, lo, dtype=torch.bool, device=self.device)
                block_mask = torch.cat([prefix, block_mask], dim=1)
            mask = block_mask[None, None]
        # With bidirectional `xt` every cached key and every own key is
        # admissible, so `None` lets SDPA take its fused path.
        sigma = -torch.log(alpha_t.clamp(min=1e-12))
        if sigma.numel() == 1:
            sigma = sigma.reshape(())
        positions = torch.arange(lo, lo + length, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(xt_block)
            # No latent on a block's first pass. `LoopholeNorm` has no bias, so
            # a zero latent would add exactly nothing: skip it, as training's
            # latent-producing pass does.
            if latent is not None:
                hidden = backbone.add_latent(hidden, latent)
            out = backbone(
                hidden,
                positions.unsqueeze(0).expand(batch, -1),
                self._cond_tokens(sigma, batch, length),
                mask,
                cond_index=None,
                past_kvs=cache.past(),
                collect_kvs=False,
                return_latent=return_latent,
            )
        return out

    def pad_rows(self, rows, fill: int | None = None) -> torch.Tensor:
        """Right-pad ragged rows to `seq_len` (default: the pad id)."""
        pad = self.pad_id if fill is None else fill
        out = torch.full(
            (len(rows), self.seq_len), pad, dtype=torch.long, device=self.device
        )
        for i, row in enumerate(rows):
            out[i, : len(row)] = torch.tensor(row, device=self.device)
        return out
