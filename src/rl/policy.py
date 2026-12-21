"""Basil-1B RL Policy: fp32 master weights + in-place synced BF16 rollout engine + DUO-ELBO scorer."""
from __future__ import annotations

import contextlib
import copy
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from .duo_loss import duo_loss
from .engine import RolloutEngine
from .lora import apply_lora, merged_state_dict
from .mask import doc_ids_to_positions
from .model import BasilInference, apply_delta, load_basil_checkpoint, load_delta


class BasilPolicy:
    """Two-copy on-policy RL policy for Basil-1B.

    - `train`: fp32 master weights (scored in eval mode with gradients enabled so loop count,
      loopholing, and dropout=0 match inference exactly).
    - `inference` / `engine`: BF16 rollout copy synced in-place via `sync()`, keeping CUDA graphs valid.
    """

    def __init__(
        self,
        ckpt_or_repo: str | Path,
        *,
        device: str | torch.device = "cuda",
        init_delta: str | Path | None = None,
        init_delta_scale: float = 1.0,
        rollout_slots: int = 32,
        max_seq: int = 2560,
        activation_checkpoint: bool = True,
        lora_rank: int = 0,
        lora_alpha: float = 64.0,
        score_precision: str = "fp32",
        loops: int | None = None,
        cuda_graphs: bool = True,
        decoder_mode: str = "stepwise",
    ):
        self.device = torch.device(device)
        self.score_precision = score_precision

        self.train, self.tokenizer, self.ckpt_dir = load_basil_checkpoint(
            ckpt_or_repo, device=self.device, dtype=torch.float32, loops=loops
        )
        if init_delta:
            apply_delta(self.train, load_delta(init_delta), scale=init_delta_scale)

        rollout_model = copy.deepcopy(self.train).to(device=self.device, dtype=torch.bfloat16)
        if hasattr(rollout_model.backbone, "rotary_emb"):
            rollout_model.backbone.rotary_emb.inv_freq.data = rollout_model.backbone.rotary_emb.inv_freq.data.float()
        rollout_model.eval()
        for p in rollout_model.parameters():
            p.requires_grad_(False)

        self.train.eval()
        self.inference = BasilInference(rollout_model, self.tokenizer, device=self.device)
        self.engine = RolloutEngine(
            self.inference,
            max_batch=rollout_slots,
            max_seq=max_seq,
            cuda_graphs=cuda_graphs and self.device.type == "cuda",
            decoder_mode=decoder_mode,
        )
        self.args = self.train.model_args
        self.bs = self.args.block_size
        self.pad_id = self.inference.pad_id
        self.stop_id = self.inference.stop_id

        self.lora_params = apply_lora(self.train, lora_rank, lora_alpha) if lora_rank > 0 else None
        if activation_checkpoint:
            layers = self.train.backbone.layers
            for key in list(layers.keys()):
                layers[key] = checkpoint_wrapper(layers[key])

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Trained weights under canonical checkpoint names (adapters folded if LoRA is enabled)."""
        if self.lora_params is not None:
            return merged_state_dict(self.train)
        return {k.replace("._checkpoint_wrapped_module", ""): v for k, v in self.train.state_dict().items()}

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        if self.lora_params is not None:
            return self.lora_params
        return [p for n, p in self.train.named_parameters() if p.requires_grad and not n.endswith("rotary_emb.inv_freq")]

    @torch.no_grad()
    def sync(self) -> None:
        """Copy trained weights into the BF16 rollout engine in-place (preserving CUDA graphs)."""
        dst = self.inference.model.state_dict()
        for name, src in self.state_dict().items():
            if name in dst:
                dst[name].copy_(src.to(dtype=dst[name].dtype))

    # ---- rollouts ----

    def prompt(self, problem: str, max_new_tokens: int, think: bool = True) -> list[int]:
        return self.inference.build_prompt(problem, max_new_tokens, think=think)

    @torch.no_grad()
    def rollout(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> list[list[int]]:
        return self.engine.generate(
            prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed
        )

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    # ---- scoring ----

    def layout(self, prompt: list[int], completion: list[int], hit_stop: bool) -> tuple[list[int], list[bool]]:
        target = list(completion) + ([self.stop_id] if hit_stop else [])
        tail = -len(target) % self.bs
        tokens = list(prompt) + target + [self.pad_id] * tail
        noised = [False] * len(prompt) + [True] * (len(target) + tail)
        return tokens, noised

    def collate(self, rows: list[tuple[list[int], list[bool]]]) -> tuple[torch.Tensor, torch.Tensor]:
        length = max(len(t) for t, _ in rows)
        length += -length % self.bs
        tokens = torch.full((len(rows), length), self.pad_id, dtype=torch.long)
        noised = torch.zeros((len(rows), length), dtype=torch.bool)
        for i, (t, n) in enumerate(rows):
            tokens[i, : len(t)] = torch.tensor(t, dtype=torch.long)
            noised[i, : len(n)] = torch.tensor(n, dtype=torch.bool)
        return tokens.to(self.device), noised.to(self.device)

    def sample_t(self, n_rows: int, n_blocks: int, t_min: float, t_max: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        u = torch.rand((n_rows, n_blocks), generator=g)
        return (t_min + (t_max - t_min) * u).to(self.device)

    def score(
        self,
        tokens: torch.Tensor,
        noised: torch.Tensor,
        t_blocks: torch.Tensor,
        seed: int,
        *,
        grad: bool,
        model: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        """Differentiable sequence score S(x0, x_t) `[N]` (higher = more likely).

        Identical `(tokens, t_blocks, seed)` guarantees identical `x_t` and Huginn latent draws `z_0`.
        """
        m = self.train if model is None else model
        ctx = contextlib.nullcontext() if grad else torch.no_grad()
        devices = [self.device] if self.device.type == "cuda" else []
        with ctx, torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            return -self._nelbo_rows(m, tokens, noised, t_blocks)

    def _nelbo_rows(
        self,
        model: torch.nn.Module,
        tokens: torch.Tensor,
        noised: torch.Tensor,
        t_blocks: torch.Tensor,
    ) -> torch.Tensor:
        args = model.model_args
        batch, seq_len = tokens.shape
        width = args.block_size
        alpha, dalpha, alpha_blocks = model._block_and_position_alpha(t_blocks, seq_len, width)
        alpha = torch.where(noised, alpha, torch.ones_like(alpha))
        dalpha = torch.where(noised, dalpha, torch.zeros_like(dalpha))
        xt = torch.where(noised, model._q_xt(tokens, alpha), tokens)

        doc_ids = torch.zeros_like(tokens)
        positions = doc_ids_to_positions(doc_ids)
        backbone = model.backbone
        prec = os.environ.get("BASIL_SCORE_PREC", self.score_precision)
        amp_enabled = tokens.device.type == "cuda" and prec != "fp32"

        with torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            hidden = backbone.tok_embeddings(torch.cat([tokens, xt], dim=1))
            positions2 = torch.cat([positions, positions], dim=1)
            sigma_compact = torch.cat(
                [alpha_blocks.new_zeros((batch, 1)), -torch.log(alpha_blocks.clamp(min=1e-12))], dim=1
            )
            cond = backbone.conditioning(sigma_compact)
            noisy_cond_index = (torch.arange(seq_len, device=tokens.device) // width + 1).expand(batch, -1)
            cond_index = torch.cat([torch.zeros_like(noisy_cond_index), noisy_cond_index], dim=1)
            attn_mask = model._build_mask(seq_len, batch, tokens.device, doc_ids, width)
            n_loops = backbone._num_loops() if args.loophole else None
            if args.loophole:
                hidden = model._loophole(hidden, positions2, cond, attn_mask, cond_index, seq_len, n_loops=n_loops)
            hidden = backbone(hidden, positions2, cond, attn_mask, cond_index=cond_index, n_loops=n_loops)
            h_sel = hidden[:, seq_len:][noised]
            out = model.output
            if prec != "head32":
                logits = F.linear(
                    h_sel, out.weight.to(h_sel.dtype), None if out.bias is None else out.bias.to(h_sel.dtype)
                )

        if prec == "head32":
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                logits = F.linear(h_sel.float(), out.weight.float(), None if out.bias is None else out.bias.float())

        terms = duo_loss(
            logits.contiguous(),
            xt[noised],
            tokens[noised],
            alpha[noised].float(),
            dalpha[noised].float(),
            torch.ones(h_sel.shape[0], device=tokens.device, dtype=torch.bool),
        )
        row, _ = noised.nonzero(as_tuple=True)
        return torch.zeros(batch, device=tokens.device, dtype=terms.dtype).index_add(0, row, terms)
