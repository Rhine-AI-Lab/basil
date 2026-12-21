"""Unified rollout generation for Basil-1B RL and Temporal Self-Distillation (TSD).

Provides:
  - `RolloutEngine`: wraps either the continuous-batched CUDA-graphed Triton engine
    (`ContinuousBatchedBasilEngine`, up to ~11k tok/s BF16 on 1x H200) or a clean
    eager fallback (for CPU tests or non-CUDA devices).
  - `TracedRolloutEngine`: extends `FastEngine` to expose post-coda hidden states so
    exact stepwise rollouts can record per-block trajectory states `x_t`, commit step
    indices `c_i`, and commit-time top-K teacher probabilities with ~0.02 ms overhead.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import BasilInference, X0KVCache


def _eager_generate_one(
    inf: BasilInference,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
) -> list[int]:
    """Reference eager block-diffusion stepwise decoder (works on both CPU and CUDA)."""
    device = inf.device
    B_sz = inf.block_size
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), inf.seq_len - p_len)
    if budget <= 0:
        return []
    end_pos = p_len + budget
    x0 = torch.full((1, end_pos + B_sz), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    cache = X0KVCache(inf.args.n_layers)
    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))

    generated: list[int] = []
    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if cache.length < lo:
            inf.extend_x0_cache(x0, lo, cache)
        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue
        noise = torch.randint(0, inf.vocab_size, (1, B_sz), device=device, generator=gen if seed is not None else None)
        xt = torch.where(valid.unsqueeze(0), noise, x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        latent_cur = None

        for step in range(n_valid):
            open_pos = valid & ~frozen
            sigma = -torch.log(alphas[step].clamp(min=1e-12))
            backbone = inf.model.backbone
            positions = torch.arange(lo, hi, device=device).unsqueeze(0)
            with torch.no_grad():
                hidden = backbone.tok_embeddings(xt)
                if latent_cur is not None and inf.loophole:
                    hidden = backbone.add_latent(hidden, latent_cur)
                cond = inf._cond_tokens(sigma, 1, B_sz)
                out, latent_cur = backbone(
                    hidden, positions, cond, None, cond_index=None, past_kvs=cache.past(),
                    collect_kvs=False, return_latent=True,
                )
                logits = inf.model.output(out).float()
                probs = F.softmax(logits, dim=-1)[0]
                if temperature > 0:
                    scaled = F.softmax(logits[0] / temperature, dim=-1)
                    if top_p < 1.0:
                        sorted_p, sorted_i = scaled.sort(dim=-1, descending=True)
                        cum = sorted_p.cumsum(dim=-1)
                        keep = (cum - sorted_p) <= top_p
                        scaled = torch.zeros_like(scaled).scatter_(-1, sorted_i, sorted_p * keep)
                        scaled = scaled / scaled.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    drawn = torch.multinomial(scaled, 1, generator=gen if seed is not None else None).squeeze(-1)
                    scores = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1)
                else:
                    scores, drawn = probs.max(dim=-1)
            pick = int(scores.masked_fill(~open_pos, float("-inf")).argmax().item())
            xt[0, pick] = drawn[pick]
            frozen[pick] = True

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)
    return generated


class RolloutEngine:
    """High-throughput rollout engine for RL (continuous-batched CUDA graphs on GPU, eager on CPU)."""

    def __init__(
        self,
        inf: BasilInference,
        *,
        max_batch: int = 32,
        max_seq: int = 2560,
        cuda_graphs: bool = True,
        decoder_mode: str = "stepwise",
        ent_thr: float = 0.35,
    ):
        self.inf = inf
        self.device = inf.device
        self.max_batch = max_batch
        self.max_seq = max_seq
        self.decoder_mode = decoder_mode
        self.ent_thr = ent_thr
        self._batched = None
        if self.device.type == "cuda" and cuda_graphs:
            from .batched_engine import ContinuousBatchedBasilEngine

            self._batched = ContinuousBatchedBasilEngine(
                inf, bs=max_batch, max_seq=max_seq, precision="bf16", use_compile=True
            )

    @torch.no_grad()
    def generate(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> list[list[int]]:
        """Generate completions (token IDs without stop token) for a batch of prompts."""
        if not prompts:
            return []
        if self._batched is not None and temperature == 0.0:
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            mode = self.decoder_mode if self.decoder_mode in ("stepwise", "eb_t015", "eb_t030", "eb_t050") else "stepwise"
            token_lists, _ = self._batched.generate_batch(
                prompts,
                max_new_tokens=max_new_tokens,
                mode=mode,
                return_ids=True,
            )
            return token_lists
        return [
            _eager_generate_one(
                self.inf, p, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed + i
            )
            for i, p in enumerate(prompts)
        ]


def build_traced_engine(inf: BasilInference, *, max_seq: int = 2048, use_compile: bool = True):
    """Build a CUDA-graphed `SigmaFastBlockEngine` subclass exposing post-coda hidden states for TSD tracing."""
    from .fast_engine import SigmaFastBlockEngine

    class TracedFastEngine(SigmaFastBlockEngine):
        def _make_denoise_fn(self, B_pad: int):
            kv_stores = self._kv_stores_read

            def _fn(xt, pos, sig, lat, lat_flag):
                h = self.bb.tok_embeddings(xt)
                if self.inf.loophole:
                    h = h + lat_flag * self.bb.loophole_norm(lat).to(h.dtype)
                c = self.bb.conditioning(sig).squeeze(1)
                out, lat_out = self.bb(
                    h, pos, c, None, cond_index=None, kv_stores=kv_stores, return_latent=True,
                )
                logits = self.inf.logits(out)
                drawn, scores, ent = self.top1_ws.run(logits)
                return drawn, scores, ent, lat_out, out

            return torch.compile(_fn, mode="default", dynamic=False) if self._use_compile else _fn

        def _capture_bucket(self, B_pad: int) -> dict:
            s_xt = torch.zeros((B_pad, self.B_sz), dtype=torch.long, device=self.device)
            s_pos = torch.arange(self.B_sz, dtype=torch.long, device=self.device).unsqueeze(0).expand(B_pad, -1).contiguous()
            s_sig = torch.ones((B_pad, 1), dtype=torch.bfloat16, device=self.device)
            s_lat = torch.zeros((B_pad, self.B_sz, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            s_lf = torch.zeros((1, 1, 1), dtype=torch.bfloat16, device=self.device)
            self.kv_len_gpu.fill_(64)

            denoise_fn = self._make_denoise_fn(B_pad)
            with torch.no_grad():
                for _ in range(3):
                    denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf)
            torch.cuda.synchronize()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(2):
                    denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                o_drawn, o_scores, o_ent, o_lat, o_hid = denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf)
            self.kv_len_gpu.zero_()
            return {
                "graph": g, "fn": denoise_fn,
                "xt": s_xt, "pos": s_pos, "sig": s_sig, "lat": s_lat, "lf": s_lf,
                "drawn": o_drawn, "scores": o_scores, "ent": o_ent, "lat_out": o_lat, "hid_out": o_hid,
            }

        @torch.no_grad()
        def forward_block_with_hidden(self, xt_batch, block_index: int, alpha_batch, latent_1):
            B_tree = xt_batch.shape[0]
            B_pad = next(b for b in self.buckets if b >= B_tree)
            g = self.graphs[B_pad]
            lo = block_index * self.B_sz
            g["xt"][:B_tree].copy_(xt_batch)
            g["pos"].copy_(torch.arange(lo, lo + self.B_sz, device=self.device).unsqueeze(0))
            sig_v = (-torch.log(alpha_batch.clamp(min=1e-12))).reshape(B_tree, 1).to(torch.bfloat16)
            g["sig"][:B_tree].copy_(sig_v)
            if latent_1 is not None and self.inf.loophole:
                g["lat"].copy_(latent_1)
                g["lf"].fill_(1.0)
            else:
                g["lf"].zero_()
            g["graph"].replay()
            return (
                g["drawn"][:B_tree],
                g["scores"][:B_tree],
                g["ent"][:B_tree],
                g["lat_out"][:B_tree],
                g["hid_out"][:B_tree],
            )

    return TracedFastEngine(inf, max_seq=max_seq, buckets=(1,), precision="bf16", use_compile=use_compile)
