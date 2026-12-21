"""Uniform-state block diffusion over a packed `[x0; xt]` row.

Each training row carries the clean sequence and its noised copy side by side
(`duo.mask`), with one diffusion time `t` per block, uniform-state corruption,
the DiT backbone (`duo.dit`) and the DUO ELBO (`duo.duo_loss`). Packed
documents are kept apart by the block mask and get their own positions.
"""

import torch
import torch.nn as nn

from basil_train.duo.dit import DiTBackbone
from basil_train.duo.duo_loss import fused_linear_duo_loss
from basil_train.duo.mask import (
    build_block_mask,
    build_dense_mask,
    doc_ids_to_index,
    doc_ids_to_positions,
)
from basil_train.duo.noise import build_noise
from basil_train.duo.packing import IGNORE_INDEX
from basil_train.duo.weights import token_weights
from basil_train.titan.protocols.model import ModelProtocol

from .args import DuoDiTModelArgs


class DuoDiT(nn.Module, ModelProtocol):
    def __init__(self, model_args: DuoDiTModelArgs):
        super().__init__()
        self.model_args = model_args
        self.backbone = DiTBackbone(
            vocab_size=model_args.vocab_size,
            hidden_size=model_args.dim,
            n_layers=model_args.n_layers,
            n_heads=model_args.n_heads,
            cond_dim=model_args.cond_dim,
            mlp_ratio=model_args.mlp_ratio,
            dropout=model_args.dropout,
            adaLN=model_args.adaLN,
            rotary_base=model_args.rotary_base,
            loop_layers=model_args.loop_layers or None,
            train_max_loops=model_args.loop_train_max_loops,
            inference_loops=model_args.loop_inference_loops,
            loop_seed=model_args.loop_seed,
            loop_iter_conditioning=model_args.loop_iter_conditioning,
            loop_input_injection=model_args.loop_input_injection,
            loop_state_init=model_args.loop_state_init,
            loophole=model_args.loophole,
        )
        self.noise = build_noise(model_args.noise_schedule, model_args.noise_eps)
        self._aux = {}

    # The generic FSDP wrapping reaches for these by name.
    @property
    def tok_embeddings(self):
        return self.backbone.tok_embeddings

    @property
    def layers(self):
        return self.backbone.layers

    @property
    def norm(self):
        return self.backbone.norm

    @property
    def output(self):
        return self.backbone.output

    def init_weights(self, buffer_device=None):
        self.backbone.init_weights(buffer_device)

    def reseed_loops(self, seed: int) -> None:
        """Restart the loop-count stream; see `DiTBackbone.reseed_loops`."""
        self.backbone.reseed_loops(seed)

    # ---- diffusion time ----

    def _sample_block_t(self, batch_size, n_blocks, device):
        """One `t` per (row, block), in `[sampling_eps, 1]`.

        Under `antithetic_sampling` the draws are stratified over the whole
        microbatch: the k-th of N draws lands in `[k/N, (k+1)/N)` and the strata
        are then shuffled across blocks. Stratifying per microbatch rather than
        over the global batch keeps it correct under packing, where the number
        of scored blocks changes every step.
        """
        u = torch.rand((batch_size, n_blocks), device=device)
        if self.model_args.antithetic_sampling:
            count = u.numel()
            strata = torch.arange(count, device=device, dtype=u.dtype)
            stratified = (u.reshape(-1) + strata) / count
            u = stratified[torch.randperm(count, device=device)].view(batch_size, n_blocks)
        floor = self.model_args.sampling_eps
        return (1.0 - floor) * u + floor

    def _block_and_position_alpha(self, t_blocks, seq_len):
        """Return schedule values at block shape and expanded token shape."""
        block = self.model_args.block_size
        dalpha_blocks, alpha_blocks = self.noise(t_blocks)
        alpha = alpha_blocks.repeat_interleave(block, dim=-1)[:, :seq_len]
        dalpha = dalpha_blocks.repeat_interleave(block, dim=-1)[:, :seq_len]
        return alpha, dalpha, alpha_blocks

    def _q_xt(self, x0, alpha):
        """Uniform-state corruption at keep-probability `alpha`.

        Keep `x0` with probability alpha, else replace it with an independent
        draw from the vocabulary (which may draw the same token). The
        `randint`-then-`rand` order is fixed, so a seeded run reproduces.
        """
        uniform = torch.randint(
            0, self.model_args.vocab_size, x0.shape, device=x0.device
        )
        move = torch.rand(x0.shape, device=x0.device) < 1 - alpha
        return torch.where(move, uniform, x0)

    @staticmethod
    def diffusion_valid(labels, diffusion_mask):
        """The scored region: the loader's `diffusion_mask`, nothing else.

        That is every token of a pretraining document, the reasoning and
        answer of an SFT row, and the alignment pad in each document's last
        block; never the prompt or row-tail pad. Callers without a mask fall
        back to the labels, which differ only in leaving alignment pad out.
        """
        if diffusion_mask is None:
            return labels != IGNORE_INDEX
        return diffusion_mask.bool()

    # ---- loopholing ----

    def _loophole(
        self, hidden, positions, cond, attn_mask, cond_index, seq_len,
        n_loops=None,
    ):
        """Add the self-conditioned latent to the noisy half of `hidden`.

        Loopholing's training step (LDDM, arXiv:2510.19304): run the model on
        the same `x_t` and `t` with no latent, detach its last hidden state, and
        take the loss on a second pass that reads it. The first pass here is
        under `no_grad` rather than a forward-then-`detach`: the gradient is
        identical (none reaches the first pass either way) and no graph is kept.

        Only the noisy stream reads a latent. The clean stream is the committed
        context -- the sampler's KV cache, which never has a previous pass of its
        own -- and it cannot see `x_t` at all, so its half of the first pass is
        identical to the second.

        Each row reads the latent with probability `loophole_self_cond_rate`
        during training, and a zero latent otherwise, which is what LDDM feeds
        when there is no previous pass. `LoopholeNorm` has no bias, so a zero
        latent adds exactly nothing: those rows, this first pass and the
        decoder's first pass of a block all see the bare embeddings. In eval every row reads it: that is how
        LDDM evaluates, and how the sampler decodes after its first pass.

        Under looped depth `n_loops` is the S the caller drew for this
        microbatch, and the first pass runs at it too, so the latent is the one
        the graded pass's own depth would have produced. Under
        `loop_state_init = "noise"` each pass still draws its own noise state,
        exactly as consecutive denoising passes do at decode time.
        """
        rate = self.model_args.loophole_self_cond_rate if self.training else 1.0
        clean, noisy = hidden[:, :seq_len], hidden[:, seq_len:]
        if rate <= 0.0:
            latent = torch.zeros_like(noisy)
        else:
            with torch.no_grad():
                _, latent = self.backbone(
                    hidden, positions, cond, attn_mask,
                    cond_index=cond_index, return_latent=True,
                    n_loops=n_loops,
                )
            latent = latent[:, seq_len:]
            if rate < 1.0:
                keep = torch.rand(
                    (latent.shape[0], 1, 1), device=latent.device
                ) < rate
                latent = torch.where(keep, latent, torch.zeros_like(latent))
        return torch.cat([clean, self.backbone.add_latent(noisy, latent)], dim=1)

    # ---- forward ----

    def forward(
        self, tokens, labels=None, doc_ids=None, diffusion_mask=None, t_blocks=None,
        **kwargs
    ):
        """Training/validation forward: the DUO ELBO, fused with the head.

        Returns `loss` (the configured token- or document-weighted ELBO),
        `diffusion_loss` (the same, detached, for logging), `per_token_loss`
        (detached, already multiplied by the token weights), `token_weights`
        (those weights; `per_token_loss / token_weights` on `valid` is each
        token's own ELBO term), `valid` and `t`.

        `t_blocks` `(B, n_blocks)` pins the per-block times instead of drawing
        them (the likelihood scorer stratifies its own); training never passes it.
        """
        del kwargs
        if labels is None:
            raise ValueError("DuoDiT trains on explicit labels; none were provided")

        args = self.model_args
        batch, seq_len = tokens.shape
        device = tokens.device
        n_blocks = (seq_len + args.block_size - 1) // args.block_size

        valid = self.diffusion_valid(labels, diffusion_mask)

        if t_blocks is None:
            t_blocks = self._sample_block_t(batch, n_blocks, device)
        alpha, dalpha, alpha_blocks = self._block_and_position_alpha(
            t_blocks, seq_len
        )

        # Only diffusion-valid positions are corrupted or scored: outside
        # `valid`, alpha = 1 and alpha' = 0.
        alpha = torch.where(valid, alpha, torch.ones_like(alpha))
        dalpha = torch.where(valid, dalpha, torch.zeros_like(dalpha))
        xt = self._q_xt(tokens, alpha)
        xt = torch.where(valid, xt, tokens)

        if doc_ids is None:
            doc_ids = torch.zeros_like(tokens)
        positions = doc_ids_to_positions(doc_ids)

        # Embed the doubled row in one gather. Concatenating the token ids first
        # joins two `(B, S)` int64 tensors; concatenating the embeddings instead
        # copies two `(B, S, D)` buffers into a third, for the same result.
        embed = self.backbone.tok_embeddings
        hidden = embed(torch.cat([tokens, xt], dim=1))
        positions = torch.cat([positions, positions], dim=1)

        # Conditioning is compact: one entry for the entire clean stream and
        # one per noisy block. It is deliberately independent of the scoring
        # mask, so every position in an xt block receives the same time.
        sigma_compact = torch.cat([
            alpha_blocks.new_zeros((batch, 1)),
            -torch.log(alpha_blocks.clamp(min=1e-12)),
        ], dim=1)
        cond = self.backbone.conditioning(sigma_compact)

        noisy_cond_index = (
            torch.arange(seq_len, device=device) // args.block_size + 1
        ).expand(batch, -1)
        cond_index = torch.cat([
            torch.zeros_like(noisy_cond_index), noisy_cond_index
        ], dim=1)

        attn_mask = self._build_mask(seq_len, batch, device, doc_ids)
        # One S per microbatch: the loophole's first pass and the graded pass
        # run the same depth. Without loopholing the backbone draws its own.
        n_loops = self.backbone._num_loops() if args.loophole else None
        if args.loophole:
            hidden = self._loophole(
                hidden, positions, cond, attn_mask, cond_index, seq_len,
                n_loops=n_loops,
            )
        hidden = self.backbone(
            hidden, positions, cond, attn_mask, cond_index=cond_index,
            n_loops=n_loops,
        )
        h_xt = hidden[:, seq_len:]

        weights = token_weights(valid, doc_ids_to_index(doc_ids), args.loss_reduction)
        loss, per_token = fused_linear_duo_loss(
            h_xt,
            self.output.weight,
            self.output.bias,
            xt,
            tokens,
            alpha,
            dalpha,
            valid,
            token_weights=weights,
        )
        out = {
            "loss": loss,
            "diffusion_loss": loss.detach(),
            "per_token_loss": per_token,
            "token_weights": weights.detach(),
            "valid": valid,
            "t": t_blocks,
        }

        aux = {}
        if self.backbone.loop_layers is not None:
            # S varies per microbatch, so what lands in the log is the last one
            # of the accumulation window, same as every other aux metric here.
            # Kept on the CPU: it is a python int already, and a device tensor
            # would only add a copy for `get_aux_metrics` to sync back.
            aux["loops"] = torch.tensor(float(self.backbone.last_num_loops))
        self._aux = aux
        return out

    def get_aux_metrics(self) -> dict[str, float]:
        """Metrics not returned as explicit forward loss components."""
        return {name: value.item() for name, value in self._aux.items()}

    def _build_mask(self, seq_len, batch, device, doc_ids):
        args = self.model_args
        if args.use_flex_attention:
            return build_block_mask(
                seq_len=seq_len,
                block_size=args.block_size,
                device=device,
                causal_x0=args.causal_x0,
                causal_xt=args.causal_xt,
                doc_ids=doc_ids,
                attention_block_size=args.flex_attention_block_size,
                compile_mask=args.compile_flex_mask,
            )
        return build_dense_mask(
            seq_len=seq_len,
            block_size=args.block_size,
            batch_size=batch,
            device=device,
            causal_x0=args.causal_x0,
            causal_xt=args.causal_xt,
            doc_ids=doc_ids,
        )


def duodit_loss(pred, labels) -> torch.Tensor:
    """Passthrough: the ELBO is computed inside forward, fused with the head."""
    del labels
    return pred["loss"]


def build_duodit_loss(job_config, **kwargs):
    del job_config, kwargs
    return duodit_loss
