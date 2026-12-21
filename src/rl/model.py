"""Standalone Basil-1B model wrapper, HF safetensors I/O, compact delta utilities, and DUO-ELBO forward."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .dit import DiTBackbone
from .duo_loss import duo_loss, fused_linear_duo_loss, triton_is_available
from .formatting import ChatTokenizer
from .mask import build_block_mask, build_dense_mask, doc_ids_to_positions

IGNORE_INDEX = -100


class LogLinearNoise(nn.Module):
    """DUO log-linear noise schedule: alpha(t) = 1 - (1 - eps) * t."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = float(eps)

    def alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - (1.0 - self.eps) * t

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.alpha_t(t)
        dalpha = torch.full_like(alpha, -(1.0 - self.eps))
        return dalpha, alpha


class X0KVCache:
    """Clean-stream (`x0`) KV cache across layers."""

    def __init__(self, n_layers: int):
        self.layers: list[list[torch.Tensor] | None] = [None] * n_layers
        self.length = 0

    def past(self) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
        return [None if kv is None else (kv[0], kv[1]) for kv in self.layers]

    def extend(self, new_kvs: list[tuple[torch.Tensor, torch.Tensor]], count: int) -> None:
        for i, (k, v) in enumerate(new_kvs):
            slot = self.layers[i]
            if slot is None:
                self.layers[i] = [k, v]
            else:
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
    loophole_self_cond_rate: float = 0.9
    use_flex_attention: bool = True
    flex_attention_block_size: int = 128
    compile_flex_mask: bool = True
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
        raw = json.loads(Path(path).read_text())
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


class BasilModel(nn.Module):
    """Standalone Basil-1B DuoDiT model supporting inference, DUO-ELBO training, RL scoring, and TSD."""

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

    def _block_and_position_alpha(
        self, t_blocks: torch.Tensor, seq_len: int, block: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        block = block or self.model_args.block_size
        dalpha_blocks, alpha_blocks = self.noise(t_blocks)
        alpha = alpha_blocks.repeat_interleave(block, dim=-1)[:, :seq_len]
        dalpha = dalpha_blocks.repeat_interleave(block, dim=-1)[:, :seq_len]
        return alpha, dalpha, alpha_blocks

    def _q_xt(self, x0: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Uniform-state corruption at keep-probability `alpha`."""
        uniform = torch.randint(0, self.model_args.vocab_size, x0.shape, device=x0.device)
        move = torch.rand(x0.shape, device=x0.device) < (1.0 - alpha)
        return torch.where(move, uniform, x0)

    def _build_mask(
        self,
        seq_len: int,
        batch: int,
        device: torch.device,
        doc_ids: torch.Tensor | None = None,
        width: int | None = None,
    ):
        args = self.model_args
        width = width or args.block_size
        use_flex = args.use_flex_attention and device.type == "cuda" and (seq_len * 2) % args.flex_attention_block_size == 0
        if use_flex:
            return build_block_mask(
                seq_len=seq_len,
                block_size=width,
                device=device,
                causal_x0=args.causal_x0,
                causal_xt=args.causal_xt,
                doc_ids=doc_ids,
                attention_block_size=args.flex_attention_block_size,
                compile_mask=args.compile_flex_mask,
            )
        return build_dense_mask(
            seq_len=seq_len,
            block_size=width,
            batch_size=batch,
            device=device,
            causal_x0=args.causal_x0,
            causal_xt=args.causal_xt,
            doc_ids=doc_ids,
        )

    def _loophole(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: Any,
        cond_index: torch.Tensor,
        seq_len: int,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        """Self-conditioning pass on the noisy stream (`x_t`)."""
        rate = self.model_args.loophole_self_cond_rate if self.training else 1.0
        clean, noisy = hidden[:, :seq_len], hidden[:, seq_len:]
        if rate <= 0.0:
            latent = torch.zeros_like(noisy)
        else:
            with torch.no_grad():
                _, latent = self.backbone(
                    hidden, positions, cond, attn_mask,
                    cond_index=cond_index, return_latent=True, n_loops=n_loops,
                )
            latent = latent[:, seq_len:]
            if rate < 1.0:
                keep = torch.rand((latent.shape[0], 1, 1), device=latent.device) < rate
                latent = torch.where(keep, latent, torch.zeros_like(latent))
        return torch.cat([clean, self.backbone.add_latent(noisy, latent)], dim=1)

    def forward_duo_elbo(
        self,
        tokens: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        diffusion_mask: torch.Tensor | None = None,
        t_blocks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact canonical DUO-ELBO training forward on a block-aligned sequence."""
        args = self.model_args
        batch, seq_len = tokens.shape
        width = args.block_size
        n_blocks = (seq_len + width - 1) // width
        if t_blocks is None:
            t_blocks = 0.005 + 0.99 * torch.rand((batch, n_blocks), device=tokens.device)
        if doc_ids is None:
            doc_ids = torch.zeros_like(tokens)
        if diffusion_mask is None:
            diffusion_mask = torch.ones_like(tokens, dtype=torch.bool) if labels is None else (labels != IGNORE_INDEX)

        valid = (labels != IGNORE_INDEX) if labels is not None else diffusion_mask.bool()
        noised = diffusion_mask.bool()

        alpha, dalpha, alpha_blocks = self._block_and_position_alpha(t_blocks, seq_len, width)
        alpha = torch.where(noised, alpha, torch.ones_like(alpha))
        dalpha = torch.where(noised, dalpha, torch.zeros_like(dalpha))
        xt = torch.where(noised, self._q_xt(tokens, alpha), tokens)

        positions = doc_ids_to_positions(doc_ids)
        backbone = self.backbone
        hidden = backbone.tok_embeddings(torch.cat([tokens, xt], dim=1))
        positions2 = torch.cat([positions, positions], dim=1)
        sigma_compact = torch.cat(
            [alpha_blocks.new_zeros((batch, 1)), -torch.log(alpha_blocks.clamp(min=1e-12))], dim=1
        )
        cond = backbone.conditioning(sigma_compact)
        noisy_cond_index = (torch.arange(seq_len, device=tokens.device) // width + 1).expand(batch, -1)
        cond_index = torch.cat([torch.zeros_like(noisy_cond_index), noisy_cond_index], dim=1)
        attn_mask = self._build_mask(seq_len, batch, tokens.device, doc_ids, width)
        n_loops = backbone._num_loops() if args.loophole else None
        if args.loophole:
            hidden = self._loophole(hidden, positions2, cond, attn_mask, cond_index, seq_len, n_loops=n_loops)
        hidden = backbone(hidden, positions2, cond, attn_mask, cond_index=cond_index, n_loops=n_loops)
        h_noisy = hidden[:, seq_len:]

        if tokens.device.type == "cuda" and triton_is_available():
            loss_sum, per_tok = fused_linear_duo_loss(
                h_noisy, self.output.weight, self.output.bias, xt, tokens, alpha.float(), dalpha.float(), valid
            )
            loss = loss_sum / valid.sum().clamp_min(1).float()
        else:
            h_sel = h_noisy[valid]
            logits = F.linear(h_sel, self.output.weight.to(h_sel.dtype), None if self.output.bias is None else self.output.bias.to(h_sel.dtype))
            terms = duo_loss(
                logits.contiguous(), xt[valid], tokens[valid], alpha[valid].float(), dalpha[valid].float(),
                torch.ones(h_sel.shape[0], device=tokens.device, dtype=torch.bool),
            )
            per_tok = torch.zeros((batch, seq_len), device=tokens.device, dtype=torch.float32)
            per_tok[valid] = terms.detach()
            loss = terms.sum() / valid.sum().clamp_min(1).float()
        return {"loss": loss, "per_token_loss": per_tok, "valid": valid}

    def forward_noisy_logits(
        self,
        x0: torch.Tensor,
        xt: torch.Tensor,
        alpha_blocks: torch.Tensor,
        select_mask: torch.Tensor,
        *,
        use_loophole: bool = True,
    ) -> torch.Tensor:
        """Parallel `[x0; xt]` forward returning fp32 logits `[M, V]` on `select_mask` positions (used by TSD)."""
        args = self.model_args
        batch, seq_len = x0.shape
        width = args.block_size
        doc_ids = torch.zeros_like(x0)
        positions = doc_ids_to_positions(doc_ids)
        backbone = self.backbone

        amp_enabled = x0.device.type == "cuda"
        with torch.autocast(device_type=x0.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            hidden = backbone.tok_embeddings(torch.cat([x0, xt], dim=1))
            positions2 = torch.cat([positions, positions], dim=1)
            sigma_compact = torch.cat(
                [alpha_blocks.new_zeros((batch, 1)), -torch.log(alpha_blocks.clamp(min=1e-12))], dim=1
            )
            cond = backbone.conditioning(sigma_compact)
            noisy_cond_index = (torch.arange(seq_len, device=x0.device) // width + 1).expand(batch, -1)
            cond_index = torch.cat([torch.zeros_like(noisy_cond_index), noisy_cond_index], dim=1)
            attn_mask = self._build_mask(seq_len, batch, x0.device, doc_ids, width)
            n_loops = backbone._num_loops()
            if use_loophole and args.loophole:
                hidden = self._loophole(hidden, positions2, cond, attn_mask, cond_index, seq_len, n_loops=n_loops)
            hidden = backbone(hidden, positions2, cond, attn_mask, cond_index=cond_index, n_loops=n_loops)
            h_sel = hidden[:, seq_len:][select_mask]
            out = self.output
            logits = F.linear(h_sel, out.weight.to(h_sel.dtype), None if out.bias is None else out.bias.to(h_sel.dtype))
        return logits.float()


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
        amp = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp):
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
        amp = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp):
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


def resolve_checkpoint_dir(ckpt_or_repo: str | Path, *, revision: str | None = None, token: str | None = None) -> Path:
    """Resolve a local HF safetensors checkpoint directory or auto-download from HuggingFace Hub."""
    local = Path(ckpt_or_repo).expanduser()
    if local.is_dir() and (local / "model.safetensors").exists():
        return local.resolve()
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=str(ckpt_or_repo),
        revision=revision,
        token=token,
        allow_patterns=["config.json", "model.safetensors", "tokenizer/*"],
    )
    return Path(downloaded)


def load_basil_checkpoint(
    ckpt_or_repo: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    loops: int | None = None,
    revision: str | None = None,
    token: str | None = None,
) -> tuple[BasilModel, ChatTokenizer, Path]:
    """Load a standalone Basil-1B safetensors checkpoint (local folder or HuggingFace Hub repo ID)."""
    ckpt_path = resolve_checkpoint_dir(ckpt_or_repo, revision=revision, token=token)
    cfg = BasilConfig.from_json(ckpt_path / "config.json")
    if loops is not None:
        cfg.loop_inference_loops = int(loops)
    tok = ChatTokenizer(str(ckpt_path / "tokenizer"), cfg.special_tokens)
    model = BasilModel(cfg)
    weights = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(weights, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device=device, dtype=dtype)
    if hasattr(model.backbone, "rotary_emb") and hasattr(model.backbone.rotary_emb, "inv_freq"):
        model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()
    return model, tok, ckpt_path


@torch.no_grad()
def save_basil_checkpoint(
    state_dict: dict[str, torch.Tensor],
    cfg: BasilConfig,
    source_ckpt_dir: str | Path,
    out_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Save a full standalone HuggingFace-compatible Basil-1B checkpoint (`model.safetensors` + `config.json` + `tokenizer/`)."""
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    clean_sd = {}
    for k, v in state_dict.items():
        clean_k = k.replace("._checkpoint_wrapped_module", "")
        if clean_k.endswith("rotary_emb.inv_freq"):
            clean_sd[clean_k] = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        else:
            clean_sd[clean_k] = v.detach().to(device="cpu", dtype=dtype).contiguous()
    save_file(clean_sd, str(out / "model.safetensors"))
    cfg.to_json(out / "config.json")
    src_tok = Path(source_ckpt_dir).expanduser() / "tokenizer"
    dst_tok = out / "tokenizer"
    if src_tok.is_dir() and src_tok.resolve() != dst_tok.resolve():
        if dst_tok.exists():
            shutil.rmtree(dst_tok)
        shutil.copytree(src_tok, dst_tok)
    return out


@torch.no_grad()
def save_delta(
    new_sd: dict[str, torch.Tensor],
    base_sd: dict[str, torch.Tensor],
    out_path: str | Path,
    *,
    meta: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Save a compact task-vector delta `new - base` as a `.pt` file and return its Frobenius L2 norm."""
    delta: dict[str, torch.Tensor] = {}
    tot_sq = 0.0
    for k, v in new_sd.items():
        clean_k = k.replace("._checkpoint_wrapped_module", "")
        if clean_k.endswith("rotary_emb.inv_freq") or clean_k not in base_sd:
            continue
        dv = v.detach().float().cpu() - base_sd[clean_k].detach().float().cpu()
        tot_sq += float(dv.pow(2).sum())
        delta[clean_k] = dv.to(dtype=dtype)
    l2 = tot_sq ** 0.5
    p = Path(out_path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"delta": delta, "meta": {**(meta or {}), "l2": round(l2, 4)}}
    torch.save(payload, p)
    return l2


def load_delta(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a compact delta `.pt` file (accepts either `{'delta': ...}` or a raw state dict)."""
    obj = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    return obj["delta"] if isinstance(obj, dict) and "delta" in obj else obj


@torch.no_grad()
def apply_delta(
    model: nn.Module,
    delta: dict[str, torch.Tensor],
    scale: float = 1.0,
) -> None:
    """Add `scale * delta` onto `model` parameters in place."""
    if scale == 0.0:
        return
    sd = model.state_dict()
    for k, dv in delta.items():
        if k in sd and not k.endswith("rotary_emb.inv_freq"):
            sd[k].copy_((sd[k].float() + dv.to(device=sd[k].device, dtype=torch.float32) * scale).to(sd[k].dtype))
