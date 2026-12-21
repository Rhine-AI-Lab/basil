"""Standalone Basil-1B DuoDiT model loader with HuggingFace Hub auto-download."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

from .dit import DiTBackbone
from .formatting import ChatTokenizer


class LogLinearNoise(nn.Module):
    """Log-linear uniform-state diffusion noise schedule: alpha_t = eps + (1 - eps)(1 - t)."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = float(eps)

    def alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return self.eps + (1.0 - self.eps) * (1.0 - t)


class X0KVCache:
    """Clean-stream KV cache (one slot per executed schedule step) used by ancestral and RES samplers."""

    __slots__ = ("slots", "length")

    def __init__(self):
        self.slots: list[list[torch.Tensor]] | None = None
        self.length = 0

    def past(self):
        return None if self.slots is None else [tuple(s) for s in self.slots]

    def extend(self, new_kvs, count: int) -> None:
        if self.slots is None:
            self.slots = [[k, v] for k, v in new_kvs]
        else:
            for slot, (k, v) in zip(self.slots, new_kvs):
                slot[0] = torch.cat([slot[0], k], dim=2)
                slot[1] = torch.cat([slot[1], v], dim=2)
        self.length += count


@dataclass
class BasilConfig:
    vocab_size: int = 65536
    dim: int = 2048
    n_layers: int = 14
    n_heads: int = 32
    cond_dim: int = 128
    mlp_ratio: int = 4
    dropout: float = 0.0
    adaLN: bool = True
    rotary_base: int = 500000
    max_seq_len: int = 16384
    pad_token_id: int = 1
    block_size: int = 32
    noise_schedule: str = "log-linear"
    noise_eps: float = 1e-3
    sampling_eps: float = 1e-3
    sampling_use_float64: bool = True
    causal_x0: bool = False
    causal_xt: bool = False
    align_prompt_to_block: bool = True
    loophole: bool = True
    loop_layers: list[int] = field(default_factory=lambda: [2, 3, 4, 5, 6])
    loop_train_max_loops: int = 4
    loop_inference_loops: int = 4
    loop_seed: int = 42
    loop_iter_conditioning: bool = False
    loop_input_injection: str | None = "prelude"
    loop_state_init: str = "noise"
    special_tokens: dict[str, str] = field(
        default_factory=lambda: {
            "im_start": "<|im_start|>",
            "im_end": "<|im_end|>",
            "think": "<think>",
            "think_end": "</think>",
            "eos": "<|endoftext|>",
            "pad": "<|pad|>",
        }
    )

    @classmethod
    def from_json(cls, path: Path) -> "BasilConfig":
        raw = json.loads(path.read_text())
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class BasilModel(nn.Module):
    """Minimal DuoDiT wrapper matching the exact checkpoint state_dict keys (`backbone.*`)."""

    def __init__(self, cfg: BasilConfig):
        super().__init__()
        self.model_args = cfg
        self.backbone = DiTBackbone(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.dim,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            cond_dim=cfg.cond_dim,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            adaLN=cfg.adaLN,
            rotary_base=cfg.rotary_base,
            loop_layers=cfg.loop_layers or None,
            train_max_loops=cfg.loop_train_max_loops,
            inference_loops=cfg.loop_inference_loops,
            loop_seed=cfg.loop_seed,
            loop_iter_conditioning=cfg.loop_iter_conditioning,
            loop_input_injection=cfg.loop_input_injection,
            loop_state_init=cfg.loop_state_init,
            loophole=cfg.loophole,
        )
        self.noise = LogLinearNoise(cfg.noise_eps)

    @property
    def output(self) -> nn.Module:
        return self.backbone.output

    @output.setter
    def output(self, mod: nn.Module) -> None:
        self.backbone.output = mod


class BasilInference:
    """Inference wrapper exposing prompt formatting, BF16 logits, and clean-stream X0KVCache helpers."""

    def __init__(self, model: BasilModel, tokenizer: ChatTokenizer, *, device: torch.device | str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.args = model.model_args
        self.seq_len = self.args.max_seq_len
        self.block_size = self.args.block_size
        self.n_blocks = self.seq_len // self.block_size
        self.vocab_size = self.args.vocab_size
        self.stop_id = tokenizer.ids["im_end"]
        self.pad_id = self.args.pad_token_id
        self.align_block = self.block_size if self.args.align_prompt_to_block else None
        self.loophole = model.backbone.loophole_norm is not None
        self.noise = model.noise

    def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    def build_prompt(self, prompt: str, reserve: int, think: bool = True) -> list[int]:
        tok, ids = self.tokenizer, self.tokenizer.ids
        tail = 0 if think else len(tok.no_think_prefill())
        context = tok.prompt_ids(prompt)
        room = self.align_block - 1 if self.align_block else 0
        if len(context) + tail + room + reserve <= self.seq_len:
            return tok.generation_prompt(context, think, self.align_block)
        text = tok.encode_text(prompt)
        overhead = len(tok.prompt_ids("")) + tail
        budget = self.seq_len - reserve - overhead - room
        if budget < 1:
            raise ValueError(f"reserve={reserve} leaves no room for a prompt in {self.seq_len} positions")
        text = text[-budget:]
        context = (
            [ids["im_start"]] + tok.encode_text("user\n") + text
            + [ids["im_end"]] + tok.encode_text("\n")
            + [ids["im_start"]] + tok.encode_text("assistant\n")
        )
        return tok.generation_prompt(context, think, self.align_block)

    def logits(self, hidden_slice: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.output(hidden_slice)

    def _cond_tokens(self, sigma_value, batch: int, length: int) -> torch.Tensor:
        backbone = self.model.backbone
        sigma = torch.as_tensor(sigma_value, device=self.device)
        if sigma.ndim == 0:
            sigma = sigma.expand(batch).unsqueeze(1)
        elif sigma.shape == (batch,):
            sigma = sigma.unsqueeze(1)
        cond = backbone.conditioning(sigma)
        return cond.expand(batch, length, -1)

    @torch.no_grad()
    def extend_x0_cache(self, x0: torch.Tensor, upto: int, cache: X0KVCache) -> None:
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
            mask = (rows[:, None] // self.block_size) >= (keys[None, :] // self.block_size)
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
        backbone = self.model.backbone
        batch, length = xt_block.shape
        lo = block_index * self.block_size
        if cache.length != lo:
            raise ValueError(f"cache holds {cache.length} clean positions, block {block_index} needs {lo}")
        mask = None
        if self.args.causal_xt:
            within = torch.arange(length, device=self.device)
            block_mask = within[:, None] >= within[None, :]
            if lo:
                prefix = torch.ones(length, lo, dtype=torch.bool, device=self.device)
                block_mask = torch.cat([prefix, block_mask], dim=1)
            mask = block_mask[None, None]
        sigma = -torch.log(alpha_t.clamp(min=1e-12))
        if sigma.numel() == 1:
            sigma = sigma.reshape(())
        positions = torch.arange(lo, lo + length, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(xt_block)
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


def resolve_checkpoint_dir(ckpt_or_repo: str | Path, *, revision: str | None = None, token: str | None = None) -> Path:
    """Resolve a local checkpoint directory or auto-download from HuggingFace Hub: `org/repo`, or a folder of
    a repo, `org/repo/path/to/folder` (e.g. `Rhine-AI/basil-1b-checkpoints/sft/step-39400`). Only the
    config, weights and tokenizer are downloaded."""
    local = Path(ckpt_or_repo).expanduser()
    if local.is_dir() and (local / "model.safetensors").exists():
        return local.resolve()
    from huggingface_hub import snapshot_download

    parts = str(ckpt_or_repo).strip("/").split("/")
    repo_id, folder = "/".join(parts[:2]), "/".join(parts[2:])
    prefix = f"{folder}/" if folder else ""
    downloaded = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token,
        allow_patterns=[f"{prefix}config.json", f"{prefix}model.safetensors", f"{prefix}tokenizer/*"],
    )
    path = Path(downloaded) / folder
    if not (path / "model.safetensors").exists():
        raise FileNotFoundError(f"{ckpt_or_repo}: no model.safetensors in {repo_id}" + (f" under {folder}/" if folder else ""))
    return path


def load_basil_checkpoint(
    ckpt_or_repo: str | Path,
    *,
    device: str | torch.device = "cuda",
    loops: int | None = None,
    revision: str | None = None,
    token: str | None = None,
) -> BasilInference:
    """Load a Basil-1B safetensors checkpoint from a local folder or HuggingFace Hub repo ID."""
    ckpt_path = resolve_checkpoint_dir(ckpt_or_repo, revision=revision, token=token)
    cfg = BasilConfig.from_json(ckpt_path / "config.json")
    if loops is not None:
        cfg.loop_inference_loops = int(loops)

    tok = ChatTokenizer(str(ckpt_path / "tokenizer"), cfg.special_tokens)
    model = BasilModel(cfg)
    weights = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(weights, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"

    model.to(device=device, dtype=torch.bfloat16)
    if hasattr(model.backbone, "rotary_emb") and hasattr(model.backbone.rotary_emb, "inv_freq"):
        model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()
    return BasilInference(model, tok, device=device)
