"""Rolling Entropy Sampling (RES, arXiv:2611.29066) & Unified EB for Basil-1B."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import BasilInference, X0KVCache
from .samplers import top_p_filter


@dataclass
class RESStats:
    tokens: int = 0
    forward_passes: int = 0
    commits: int = 0
    total_committed: int = 0
    revisions: int = 0
    accept_events: int = 0
    elapsed_s: float = 0.0

    @property
    def tpf(self) -> float:
        return self.tokens / max(1, self.forward_passes)

    @property
    def tps(self) -> float:
        return self.tokens / max(1e-6, self.elapsed_s)

    @property
    def acc_per_iter(self) -> float:
        return self.tpf


def eb_accept_mask(entropies: torch.Tensor, gamma: float, frozen: torch.Tensor | None = None) -> torch.Tensor:
    """Exact Eq. (6) Entropy-Bound acceptance set A_gamma."""
    W = entropies.numel()
    if W == 0:
        return torch.zeros(0, dtype=torch.bool, device=entropies.device)
    if frozen is not None and bool(frozen.all()):
        return torch.ones(W, dtype=torch.bool, device=entropies.device)

    eff_h = entropies.float()
    if frozen is not None:
        eff_h = eff_h.masked_fill(frozen, float("inf"))
        n_open = int((~frozen).sum().item())
    else:
        n_open = W

    order = torch.argsort(eff_h, descending=False)
    sorted_h = eff_h[order[:n_open]]
    err = torch.cumsum(sorted_h, dim=0) - sorted_h
    n_acc = max(1, min(int((err <= float(gamma)).sum().item()), n_open))

    acc = torch.zeros(W, dtype=torch.bool, device=entropies.device)
    acc[order[:n_acc]] = True
    if frozen is not None:
        acc = acc | frozen
    return acc


def _longest_prefix(mask: torch.Tensor) -> int:
    if mask.numel() == 0:
        return 0
    if bool(mask.all()):
        return int(mask.numel())
    return int(torch.nonzero(~mask, as_tuple=False)[0].item())


def _build_res_mask(cache_len: int, l_prev: int, w_den: int, device: torch.device) -> torch.Tensor:
    q_len = l_prev + w_den
    kv_len = cache_len + q_len
    mask = torch.zeros((q_len, kv_len), dtype=torch.bool, device=device)
    if l_prev > 0:
        mask[:l_prev, :cache_len] = True
        mask[:l_prev, cache_len : cache_len + l_prev] = torch.tril(torch.ones((l_prev, l_prev), dtype=torch.bool, device=device))
    if w_den > 0:
        mask[l_prev:, :] = True
    return mask[None, None]


def _window_sigmas(
    inf: BasilInference,
    w_den: int,
    *,
    sigma_mode: str,
    step_in_block: int,
    max_steps: int,
    n_accepted_prev: int,
    ever_accepted_mask: torch.Tensor | None = None,
    t_min: float = 0.03,
    t_max: float = 0.95,
) -> torch.Tensor:
    device = inf.device
    if sigma_mode == "per_tok":
        t_noisy = max(0.05, 1.0 - step_in_block / max(1, max_steps))
        if ever_accepted_mask is not None and ever_accepted_mask.numel() == w_den:
            ts = torch.where(ever_accepted_mask, torch.full((w_den,), t_min, device=device), torch.full((w_den,), t_noisy, device=device))
        else:
            ts = torch.full((w_den,), t_noisy, device=device)
    elif sigma_mode == "position":
        ts = torch.tensor([t_min], device=device) if w_den == 1 else torch.linspace(t_min, t_max, w_den, device=device)
    elif sigma_mode == "adaptive":
        ts = torch.full((w_den,), max(0.02, min(1.0, (w_den - n_accepted_prev) / max(1, w_den))), device=device)
    elif sigma_mode == "schedule":
        ts = torch.full((w_den,), max(0.01, 1.0 - step_in_block / max(1, max_steps)), device=device)
    else:
        raise ValueError(f"Unknown sigma_mode={sigma_mode!r}")
    alpha_t = inf.noise.alpha_t(ts)
    return (-torch.log(alpha_t.clamp(min=1e-12))).unsqueeze(0)


@torch.no_grad()
def generate_res(
    inf: BasilInference,
    prompt: str | list[int],
    *,
    max_new_tokens: int = 1024,
    think: bool = True,
    window_size: int = 32,
    gamma: float = 0.15,
    min_shift: int = 8,
    temperature: float = 0.0,
    temp_decay: float = 0.0,
    top_p: float = 1.0,
    renoise: bool = True,
    freeze: bool = True,
    sigma_mode: str = "per_tok",
    simultaneous_encode: bool = True,
    max_steps_without_commit: int = 32,
) -> tuple[str, RESStats]:
    """Rolling Entropy Sampling (`min_shift < window_size`) or Unified EB (`min_shift == window_size`)."""
    t0 = time.time()
    stats = RESStats()
    device = inf.device
    backbone = inf.model.backbone
    V = inf.vocab_size
    stop_id = inf.stop_id

    prompt_ids = inf.build_prompt(prompt, max_new_tokens, think=think) if isinstance(prompt, str) else list(prompt)
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), inf.seq_len - p_len)
    if budget <= 0:
        return "", stats

    cache = X0KVCache()
    x0_prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    inf.extend_x0_cache(x0_prompt, p_len, cache)
    stats.forward_passes += 1

    W = min(int(window_size), budget)
    l_min = max(1, min(int(min_shift), W))
    window = torch.randint(0, V, (W,), dtype=torch.long, device=device)
    latent_win: torch.Tensor | None = None
    ever_accepted = torch.zeros(W, dtype=torch.bool, device=device)
    prev_accepted_toks = torch.full((W,), -1, dtype=torch.long, device=device)
    frozen_mask = torch.zeros(W, dtype=torch.bool, device=device) if freeze else None

    pending_commit: torch.Tensor | None = None
    generated: list[int] = []
    steps_since_commit = 0
    n_acc_prev = 0

    while len(generated) < budget:
        remaining = budget - len(generated)
        l_prev = int(pending_commit.numel()) if pending_commit is not None else 0
        w_den = min(W, remaining)

        if window.numel() < w_den:
            extra = w_den - window.numel()
            window = torch.cat([window, torch.randint(0, V, (extra,), dtype=torch.long, device=device)])
            ever_accepted = torch.cat([ever_accepted, torch.zeros(extra, dtype=torch.bool, device=device)])
            prev_accepted_toks = torch.cat([prev_accepted_toks, torch.full((extra,), -1, dtype=torch.long, device=device)])
            if frozen_mask is not None:
                frozen_mask = torch.cat([frozen_mask, torch.zeros(extra, dtype=torch.bool, device=device)])
            if latent_win is not None:
                latent_win = torch.cat([latent_win, torch.zeros((1, extra, latent_win.shape[-1]), dtype=latent_win.dtype, device=device)], dim=1)
        win_active = window[:w_den]

        if not simultaneous_encode and l_prev > 0:
            enc_pos = torch.arange(cache.length, cache.length + l_prev, device=device).unsqueeze(0)
            enc_mask = _build_res_mask(cache.length, l_prev, 0, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_enc = backbone.tok_embeddings(pending_commit.unsqueeze(0))
                cond_enc = backbone.conditioning(torch.zeros((1, l_prev), device=device))
                _, new_kvs = backbone(h_enc, enc_pos, cond_enc, enc_mask, cond_index=None, past_kvs=cache.past(), collect_kvs=True, return_latent=False)
            cache.extend(new_kvs, l_prev)
            stats.forward_passes += 1
            pending_commit = None
            l_prev = 0

        seq_toks = torch.cat([pending_commit, win_active], dim=0).unsqueeze(0) if l_prev > 0 else win_active.unsqueeze(0)
        q_len = seq_toks.shape[1]
        pos = torch.arange(cache.length, cache.length + q_len, device=device).unsqueeze(0)
        mask = _build_res_mask(cache.length, l_prev, w_den, device)
        den_sigma = _window_sigmas(
            inf, w_den, sigma_mode=sigma_mode, step_in_block=steps_since_commit,
            max_steps=max_steps_without_commit, n_accepted_prev=n_acc_prev, ever_accepted_mask=ever_accepted[:w_den],
        )
        sigma_all = torch.cat([torch.zeros((1, l_prev), device=device), den_sigma], dim=1) if l_prev > 0 else den_sigma

        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(seq_toks)
            if inf.loophole and latent_win is not None:
                lat_slice = latent_win[:, :w_den, :]
                if l_prev > 0:
                    hidden = torch.cat([hidden[:, :l_prev, :], backbone.add_latent(hidden[:, l_prev:, :], lat_slice)], dim=1)
                else:
                    hidden = backbone.add_latent(hidden, lat_slice)
            cond = backbone.conditioning(sigma_all)
            collect = l_prev > 0
            ret = backbone(hidden, pos, cond, mask, cond_index=None, past_kvs=cache.past(), collect_kvs=collect, return_latent=inf.loophole)
            if collect and inf.loophole:
                out_h, new_kvs, new_lat = ret
            elif collect:
                out_h, new_kvs, new_lat = ret[0], ret[1], None
            elif inf.loophole:
                out_h, new_kvs, new_lat = ret[0], None, ret[1]
            else:
                out_h, new_kvs, new_lat = ret, None, None
        stats.forward_passes += 1

        if collect and new_kvs is not None:
            cache.extend([(k[:, :, :l_prev, :].contiguous(), v[:, :, :l_prev, :].contiguous()) for k, v in new_kvs], l_prev)
            pending_commit = None

        logits = inf.logits(out_h[:, l_prev:, :])[0]
        if inf.loophole and new_lat is not None:
            den_lat = new_lat[:, l_prev:, :]
            latent_win = den_lat if (latent_win is None or latent_win.shape[1] == w_den) else torch.cat([den_lat, latent_win[:, w_den:, :]], dim=1)

        probs_t1 = F.softmax(logits.float(), dim=-1)
        ent = -(probs_t1 * probs_t1.clamp_min(1e-12).log()).sum(dim=-1)

        if temperature <= 0.0:
            x_hat = probs_t1.argmax(dim=-1)
        else:
            if temp_decay > 0.0 and w_den > 1:
                pos_frac = torch.linspace(0.0, 1.0, w_den, device=device)
                t_pos = (temperature * (1.0 - temp_decay * (1.0 - pos_frac))).clamp_min(1e-3).unsqueeze(-1)
                draw_p = F.softmax(logits.float() / t_pos, dim=-1)
            else:
                draw_p = F.softmax(logits.float() / temperature, dim=-1)
            draw_p = top_p_filter(draw_p, top_p)
            x_hat = torch.multinomial(draw_p, 1).squeeze(-1)

        f_slice = frozen_mask[:w_den] if frozen_mask is not None else None
        acc = eb_accept_mask(ent, gamma, frozen=f_slice)
        n_acc_prev = int(acc.sum().item())

        already = ever_accepted[:w_den] & acc
        if bool(already.any()):
            stats.revisions += int((already & (prev_accepted_toks[:w_den] != x_hat)).sum().item())
            stats.accept_events += int(already.sum().item())

        if freeze and frozen_mask is not None:
            newly_acc = acc & ~frozen_mask[:w_den]
            new_win = torch.where(newly_acc, x_hat, win_active)
            if renoise:
                unacc = ~acc & ~frozen_mask[:w_den]
                new_win = torch.where(unacc, torch.randint(0, V, (w_den,), dtype=torch.long, device=device), new_win)
            frozen_mask[:w_den] = frozen_mask[:w_den] | acc
        else:
            new_win = torch.where(acc, x_hat, torch.randint(0, V, (w_den,), dtype=torch.long, device=device) if renoise else win_active)

        window[:w_den] = new_win
        ever_accepted[:w_den] = ever_accepted[:w_den] | acc
        prev_accepted_toks[:w_den] = torch.where(acc, x_hat, prev_accepted_toks[:w_den])

        pref = _longest_prefix(acc)
        steps_since_commit += 1
        eff_l_min = min(l_min, w_den)
        commit_len = 0
        if pref >= eff_l_min:
            commit_len = pref
        elif steps_since_commit >= max_steps_without_commit:
            commit_len = w_den if l_min >= W else max(1, pref, eff_l_min)
            window[:commit_len] = torch.where(acc[:commit_len], window[:commit_len], x_hat[:commit_len])

        if commit_len > 0:
            committed = window[:commit_len].clone()
            toks_list = committed.tolist()
            saw_stop = stop_id in toks_list
            generated.extend(toks_list[: toks_list.index(stop_id)] if saw_stop else toks_list)
            stats.commits += 1
            stats.total_committed += commit_len
            steps_since_commit = 0
            if saw_stop or len(generated) >= budget:
                break

            pending_commit = committed
            next_W = min(W, budget - len(generated))
            tail_keep = window[commit_len:]
            if tail_keep.numel() < next_W:
                need = next_W - tail_keep.numel()
                window = torch.cat([tail_keep, torch.randint(0, V, (need,), dtype=torch.long, device=device)])
                ever_accepted = torch.cat([ever_accepted[commit_len:], torch.zeros(need, dtype=torch.bool, device=device)])
                prev_accepted_toks = torch.cat([prev_accepted_toks[commit_len:], torch.full((need,), -1, dtype=torch.long, device=device)])
                if frozen_mask is not None:
                    frozen_mask = torch.cat([frozen_mask[commit_len:], torch.zeros(need, dtype=torch.bool, device=device)])
                if latent_win is not None:
                    lat_keep = latent_win[:, commit_len:, :]
                    latent_win = torch.cat([lat_keep, torch.zeros((1, need, lat_keep.shape[-1]), dtype=lat_keep.dtype, device=device)], dim=1)
            else:
                window = tail_keep[:next_W].clone()
                ever_accepted = ever_accepted[commit_len : commit_len + next_W].clone()
                prev_accepted_toks = prev_accepted_toks[commit_len : commit_len + next_W].clone()
                if frozen_mask is not None:
                    frozen_mask = frozen_mask[commit_len : commit_len + next_W].clone()
                if latent_win is not None:
                    latent_win = latent_win[:, commit_len : commit_len + next_W, :].clone()
            n_acc_prev = int(ever_accepted.sum().item())

    stats.tokens = len(generated)
    stats.elapsed_s = time.time() - t0
    return inf.decode(generated, skip_special_tokens=False), stats
