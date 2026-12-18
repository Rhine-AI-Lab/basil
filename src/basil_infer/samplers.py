"""Fast speculative and gated order-free samplers for SigmaFastBlockEngine."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .fast_engine import SigmaFastBlockEngine, derive_block_seed, fresh_noise
from .model import BasilInference, X0KVCache


@dataclass
class HybridStats:
    tokens: int = 0
    forward_passes: int = 0
    verify_iters: int = 0
    total_accepted: int = 0
    total_free_commits: int = 0
    total_draft_k: int = 0
    total_tree_nodes: int = 0
    mix_order_hits: int = 0
    elapsed_s: float = 0.0

    @property
    def tps(self) -> float:
        return self.tokens / max(self.elapsed_s, 1e-6)

    @property
    def tpf(self) -> float:
        return self.tokens / max(self.forward_passes, 1)

    @property
    def acc_per_iter(self) -> float:
        return self.total_accepted / max(self.verify_iters, 1)


# Verified paper presets (exact configs from Basil-1B Table 1 / Table 2)
DECODE_PRESETS: dict[str, tuple[str, dict]] = {
    # Exact 1-token-per-step baseline (~330 tok/s BF16)
    "stepwise": ("stepwise", {}),
    # Strict lossless self-speculative Mix-Order SSD (BF16 ~651 tok/s, FP8 ~761 tok/s)
    "lossless": ("eb_ssd", dict(gamma_draft=10.0, k_min=4, k_max=4, gamma_free=0.0, tau_free=0.0, mix_order=True)),
    # Peak-accuracy TSD BF16 mode: 50.93% full 2,483-Q avg @ 903 tok/s (BF16) / 1,035 tok/s (FP8)
    "prefix_eb": ("eb_ssd", dict(gamma_draft=1.0, k_min=1, k_max=6, gamma_free=0.15, tau_free=0.15, max_free=6, mix_order=False)),
    # Faster Prefix-EB (t030): ~1,126 tok/s FP8
    "prefix_eb_t030": ("eb_ssd", dict(gamma_draft=1.2, k_min=1, k_max=6, gamma_free=0.30, tau_free=0.30, max_free=8, mix_order=False)),
    # Recommended fast Gated Order-Free + free commits: 1,185 tok/s (basil-1b 49.71%) / 1,318 tok/s (basil-1b-tsd 48.68%)
    "gated_of": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.15, tau_free=0.15, max_free=6)),
    # Gated Order-Free with 0 free commits (tau_of=0.80, max_gap=0.25): 1,111 tok/s (basil-1b 49.78%) / 1,233 tok/s (basil-1b-tsd)
    "gated_of_nofree": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.0, tau_free=0.0)),
    # Conservative Gated Order-Free (0 free commits, tau_of=0.50, max_gap=0.15)
    "gated_of_strict": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.50, max_gap=0.15, tau_draft=0.90, gamma_free=0.0, tau_free=0.0)),
    # Max-speed unconstrained Order-Free (0 free commits): 1,459 tok/s FP8 (47.10% basil-1b-tsd)
    "self_of": ("gated_of", dict(k_min=11, k_max=11, tau_of=1e9, max_gap=1e9, tau_draft=0.0, gamma_free=0.0, tau_free=0.0)),
}


@torch.no_grad()
def generate_stepwise(
    engine: SigmaFastBlockEngine,
    prompt: list[int],
    *,
    max_new_tokens: int = 1024,
    seed: int | None = None,
) -> tuple[list[int], HybridStats]:
    """Reference stepwise commit_k=1 block-diffusion sampler."""
    t0 = time.time()
    stats = HybridStats()
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], stats

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    generated: list[int] = []

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            stats.forward_passes += engine.extend_cache(x0, lo, seed=seed, prompt_ids=prompt)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise(inf, (1, B_sz), seed=seed, prompt_ids=prompt, block_idx=b), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        latent_cur = None

        for step in range(n_valid):
            open_pos = valid & ~frozen
            ns = derive_block_seed(seed, prompt, (b << 12) | step) if seed is not None else None
            drawn, scores, _, lat_out = engine.forward_block(xt, b, alphas[step : step + 1].reshape(1, 1), latent_cur, noise_seed=ns)
            stats.forward_passes += 1
            latent_cur = lat_out
            pick = scores[0].masked_fill(~open_pos, float("-inf")).argmax()
            xt[0, pick] = drawn[0, pick]
            frozen[pick] = True
            stats.verify_iters += 1
            stats.total_accepted += 1

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    stats.tokens = len(generated)
    stats.elapsed_s = time.time() - t0
    return generated, stats


@torch.no_grad()
def generate_eb_ssd(
    engine: SigmaFastBlockEngine,
    prompt: list[int],
    *,
    max_new_tokens: int = 1024,
    gamma_draft: float = 1.0,
    k_min: int = 1,
    k_max: int = 6,
    gamma_free: float = 0.0,
    tau_free: float = 0.0,
    max_free: int = 6,
    mix_order: bool = False,
    seed: int | None = None,
) -> tuple[list[int], HybridStats]:
    """Self-Speculative Decoding (lossless Mix-Order SSD and Prefix-EB)."""
    t0 = time.time()
    stats = HybridStats()
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], stats

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    max_b = max(engine.buckets)
    generated: list[int] = []

    nodes_xt_buf = torch.empty((max_b, B_sz), dtype=torch.long, device=device)
    nodes_alpha_buf = torch.empty((max_b, 1), dtype=torch.float32, device=device)
    d_cur = torch.empty(B_sz, dtype=torch.long, device=device)
    c_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    ent_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    lat_cur_buf = torch.empty((1, B_sz, engine.hidden_size), dtype=torch.bfloat16, device=device)

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            stats.forward_passes += engine.extend_cache(x0, lo, seed=seed, prompt_ids=prompt)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_open = int(valid.sum().item())
        if n_open == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise(inf, (1, B_sz), seed=seed, prompt_ids=prompt, block_idx=b), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)

        step = 0
        ns0 = derive_block_seed(seed, prompt, (b << 12) | 0) if seed is not None else None
        d0, c0, e0, lat0 = engine.forward_block(xt, b, alphas[0:1].reshape(1, 1), None, noise_seed=ns0)
        stats.forward_passes += 1
        d_cur.copy_(d0[0])
        c_cur.copy_(c0[0])
        ent_cur.copy_(e0[0])
        lat_cur_buf.copy_(lat0[0:1])

        while n_open > 0:
            open_pos = valid & ~frozen
            masked_c = c_cur.masked_fill(~open_pos, float("-inf"))
            _, sort_idx = torch.sort(masked_c, dim=0, descending=True, stable=True)
            k_scan = min(n_open, max_free + k_max + 2)
            top_idx = sort_idx[:k_scan]
            cand_all = top_idx.tolist()
            ent_vals = ent_cur[top_idx].tolist()
            d_vals = d_cur[top_idx].tolist()

            n_free = 1
            if tau_free > 0.0 and gamma_free > 0.0 and len(cand_all) > 1:
                h_sum = ent_vals[0]
                h_max = ent_vals[0]
                if ent_vals[0] <= tau_free:
                    for idx_c in range(1, min(len(cand_all), max_free)):
                        hv = ent_vals[idx_c]
                        if hv > tau_free:
                            break
                        nh_sum = h_sum + hv
                        nh_max = max(h_max, hv)
                        if (nh_sum - nh_max) <= gamma_free:
                            n_free += 1
                            h_sum, h_max = nh_sum, nh_max
                        else:
                            break

            rem_cands = ent_vals[n_free:]
            if not rem_cands:
                m = 0
            elif gamma_draft <= 0.0 or k_min == k_max:
                m = min(k_max, len(rem_cands))
            else:
                m = min(k_min, len(rem_cands))
                h_sum = sum(rem_cands[:m])
                h_max = max(rem_cands[:m]) if m > 0 else 0.0
                for idx_c in range(m, min(k_max, len(rem_cands))):
                    hv = rem_cands[idx_c]
                    nh_sum = h_sum + hv
                    nh_max = max(h_max, hv)
                    if (nh_sum - nh_max) <= gamma_draft:
                        m += 1
                        h_sum, h_max = nh_sum, nh_max
                    else:
                        break

            free_idx = top_idx[:n_free]
            xt[0, free_idx] = d_cur[free_idx]
            frozen[free_idx] = True
            step += n_free
            n_open -= n_free
            stats.total_free_commits += max(0, n_free - 1)

            if n_open <= 0:
                stats.verify_iters += 1
                stats.total_accepted += n_free
                break

            m = min(m, (max_b // 2) if mix_order else (max_b - 1), n_open)
            draft_pos = cand_all[n_free : n_free + m]
            draft_tok = d_vals[n_free : n_free + m]
            stats.total_draft_k += m

            need_leaf = n_open > m
            n_primary = (m + 1) if need_leaf else m

            nodes_xt_buf[0].copy_(xt[0])
            nodes_alpha_buf[0, 0] = alphas[min(step, B_sz - 1)]
            for j in range(1, n_primary):
                nodes_xt_buf[j].copy_(nodes_xt_buf[j - 1])
                nodes_xt_buf[j, draft_pos[j - 1]] = draft_tok[j - 1]
                nodes_alpha_buf[j, 0] = alphas[min(step + j, B_sz - 1)]

            n_nodes = n_primary
            mix_map: dict[int, int] = {}
            if mix_order and m >= 2:
                for j in range(0, m - 1):
                    if step + j + 1 < B_sz and n_nodes < max_b:
                        nodes_xt_buf[n_nodes].copy_(nodes_xt_buf[j])
                        nodes_xt_buf[n_nodes, draft_pos[j + 1]] = draft_tok[j + 1]
                        nodes_alpha_buf[n_nodes, 0] = alphas[step + j + 1]
                        mix_map[j] = n_nodes
                        n_nodes += 1

            stats.total_tree_nodes += n_nodes
            ns_v = derive_block_seed(seed, prompt, (b << 12) | (step + 1)) if seed is not None else None
            drawn_batch, scores_batch, ent_batch, lat_out = engine.forward_block(
                nodes_xt_buf[:n_nodes], b, nodes_alpha_buf[:n_nodes], lat_cur_buf, noise_seed=ns_v
            )
            stats.forward_passes += 1

            open_mat = (valid & ~frozen).unsqueeze(0).expand(m, -1).clone()
            for j in range(1, m):
                open_mat[j, draft_pos[:j]] = False
            pred_pos_vec = scores_batch[:m].masked_fill(~open_mat, float("-inf")).argmax(dim=1)
            pred_tok_vec = drawn_batch[:m].gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)
            pred_pos_list = pred_pos_vec.tolist()
            pred_tok_list = pred_tok_vec.tolist()

            accepted_extra = 0
            next_node_idx = 0
            matched_all = True
            for j in range(m):
                p_pos = pred_pos_list[j]
                p_tok = pred_tok_list[j]
                if p_pos == draft_pos[j] and p_tok == draft_tok[j]:
                    xt[0, p_pos] = p_tok
                    frozen[p_pos] = True
                    step += 1
                    n_open -= 1
                    accepted_extra += 1
                else:
                    if mix_order and j in mix_map and p_pos == draft_pos[j + 1] and p_tok == draft_tok[j + 1]:
                        xt[0, p_pos] = p_tok
                        frozen[p_pos] = True
                        step += 1
                        n_open -= 1
                        accepted_extra += 1
                        stats.mix_order_hits += 1
                        next_node_idx = mix_map[j]
                        matched_all = False
                        break
                    next_node_idx = j
                    matched_all = False
                    break

            stats.verify_iters += 1
            stats.total_accepted += n_free + accepted_extra

            if matched_all:
                if not need_leaf:
                    break
                next_node_idx = m

            d_cur.copy_(drawn_batch[next_node_idx])
            c_cur.copy_(scores_batch[next_node_idx])
            ent_cur.copy_(ent_batch[next_node_idx])
            lat_cur_buf.copy_(lat_out[next_node_idx : next_node_idx + 1])

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    stats.tokens = len(generated)
    stats.elapsed_s = time.time() - t0
    return generated, stats


@torch.no_grad()
def generate_gated_orderfree(
    engine: SigmaFastBlockEngine,
    prompt: list[int],
    *,
    max_new_tokens: int = 1024,
    k_min: int = 3,
    k_max: int = 11,
    tau_of: float = 0.80,
    max_gap: float = 0.25,
    tau_draft: float = 1.20,
    gamma_free: float = 0.0,
    tau_free: float = 0.0,
    max_free: int = 6,
    seed: int | None = None,
) -> tuple[list[int], HybridStats]:
    """Confidence/Entropy-Gated Order-Free Self-Speculative Decoding (1 pass/iter, 0 leakage)."""
    t0 = time.time()
    stats = HybridStats()
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], stats

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    max_b = max(engine.buckets)
    generated: list[int] = []

    nodes_xt_buf = torch.empty((max_b, B_sz), dtype=torch.long, device=device)
    nodes_alpha_buf = torch.empty((max_b, 1), dtype=torch.float32, device=device)
    d_cur = torch.empty(B_sz, dtype=torch.long, device=device)
    c_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    ent_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    lat_cur_buf = torch.empty((1, B_sz, engine.hidden_size), dtype=torch.bfloat16, device=device)

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            stats.forward_passes += engine.extend_cache(x0, lo, seed=seed, prompt_ids=prompt)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_open = int(valid.sum().item())
        if n_open == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise(inf, (1, B_sz), seed=seed, prompt_ids=prompt, block_idx=b), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)

        step = 0
        ns0 = derive_block_seed(seed, prompt, (b << 12) | 0) if seed is not None else None
        d0, c0, e0, lat0 = engine.forward_block(xt, b, alphas[0:1].reshape(1, 1), None, noise_seed=ns0)
        stats.forward_passes += 1
        d_cur.copy_(d0[0])
        c_cur.copy_(c0[0])
        ent_cur.copy_(e0[0])
        lat_cur_buf.copy_(lat0[0:1])

        while n_open > 0:
            open_pos = valid & ~frozen
            masked_c = c_cur.masked_fill(~open_pos, float("-inf"))
            _, sort_idx = torch.sort(masked_c, dim=0, descending=True, stable=True)
            k_scan = min(n_open, max_free + k_max + 2)
            top_idx = sort_idx[:k_scan]
            cand_all = top_idx.tolist()
            ent_vals = ent_cur[top_idx].tolist()
            d_vals = d_cur[top_idx].tolist()

            n_free = 1
            if tau_free > 0.0 and gamma_free > 0.0 and len(cand_all) > 1:
                h_sum = ent_vals[0]
                h_max = ent_vals[0]
                if ent_vals[0] <= tau_free:
                    for idx_c in range(1, min(len(cand_all), max_free)):
                        hv = ent_vals[idx_c]
                        if hv > tau_free:
                            break
                        nh_sum = h_sum + hv
                        nh_max = max(h_max, hv)
                        if (nh_sum - nh_max) <= gamma_free:
                            n_free += 1
                            h_sum, h_max = nh_sum, nh_max
                        else:
                            break

            free_idx = top_idx[:n_free]
            xt[0, free_idx] = d_cur[free_idx]
            frozen[free_idx] = True
            step += n_free
            n_open -= n_free
            stats.total_free_commits += max(0, n_free - 1)

            if n_open <= 0:
                stats.verify_iters += 1
                stats.total_accepted += n_free
                break

            rem_ents = ent_vals[n_free:]
            if tau_draft > 0.0 and k_min < k_max:
                m_dyn = 0
                for hv in rem_ents[:k_max]:
                    if hv <= tau_draft:
                        m_dyn += 1
                    else:
                        break
                m = max(k_min, min(k_max, m_dyn + 1))
            else:
                m = k_max
            m = min(m, max_b - 1, n_open)
            draft_pos = cand_all[n_free : n_free + m]
            draft_tok = d_vals[n_free : n_free + m]
            stats.total_draft_k += m

            need_leaf = n_open > m
            n_nodes = (m + 1) if need_leaf else m
            nodes_xt_buf[0].copy_(xt[0])
            nodes_alpha_buf[0, 0] = alphas[min(step, B_sz - 1)]
            for j in range(1, n_nodes):
                nodes_xt_buf[j].copy_(nodes_xt_buf[j - 1])
                nodes_xt_buf[j, draft_pos[j - 1]] = draft_tok[j - 1]
                nodes_alpha_buf[j, 0] = alphas[min(step + j, B_sz - 1)]

            stats.total_tree_nodes += n_nodes
            ns_v = derive_block_seed(seed, prompt, (b << 12) | (step + 1)) if seed is not None else None
            drawn_batch, scores_batch, ent_batch, lat_out = engine.forward_block(
                nodes_xt_buf[:n_nodes], b, nodes_alpha_buf[:n_nodes], lat_cur_buf, noise_seed=ns_v
            )
            stats.forward_passes += 1

            open_mat = (valid & ~frozen).unsqueeze(0).expand(m, -1).clone()
            for j in range(1, m):
                open_mat[j, draft_pos[:j]] = False
            masked_s = scores_batch[:m].masked_fill(~open_mat, float("-inf"))
            pred_pos_vec = masked_s.argmax(dim=1)
            pred_score_vec = masked_s.gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)
            pred_tok_vec = drawn_batch[:m].gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)

            dpos_t = torch.tensor(draft_pos, dtype=torch.long, device=device)
            v_tok_vec = drawn_batch[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1)
            v_score_vec = scores_batch[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1)
            v_ent_vec = ent_batch[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1)

            pred_pos_list = pred_pos_vec.tolist()
            pred_score_list = pred_score_vec.tolist()
            pred_tok_list = pred_tok_vec.tolist()
            v_tok_list = v_tok_vec.tolist()
            v_score_list = v_score_vec.tolist()
            v_ent_list = v_ent_vec.tolist()

            accepted_extra = 0
            next_node_idx = 0
            matched_all = True
            for j in range(m):
                dp, dt = draft_pos[j], draft_tok[j]
                exact_ok = (pred_pos_list[j] == dp) and (pred_tok_list[j] == dt)
                gated_of_ok = (
                    (v_tok_list[j] == dt)
                    and (v_ent_list[j] <= tau_of)
                    and ((pred_score_list[j] - v_score_list[j]) <= max_gap)
                )
                if exact_ok or gated_of_ok:
                    xt[0, dp] = dt
                    frozen[dp] = True
                    step += 1
                    n_open -= 1
                    accepted_extra += 1
                else:
                    next_node_idx = j
                    matched_all = False
                    break

            stats.verify_iters += 1
            stats.total_accepted += n_free + accepted_extra

            if matched_all:
                if not need_leaf:
                    break
                next_node_idx = m

            d_cur.copy_(drawn_batch[next_node_idx])
            c_cur.copy_(scores_batch[next_node_idx])
            ent_cur.copy_(ent_batch[next_node_idx])
            lat_cur_buf.copy_(lat_out[next_node_idx : next_node_idx + 1])

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    stats.tokens = len(generated)
    stats.elapsed_s = time.time() - t0
    return generated, stats


def generate(
    engine: SigmaFastBlockEngine,
    prompt: str | list[int],
    *,
    mode: str = "gated_of",
    max_new_tokens: int = 1024,
    think: bool = True,
    seed: int | None = None,
) -> tuple[str, HybridStats]:
    """High-level generation helper accepting either a raw prompt string or pre-encoded token IDs."""
    if mode not in DECODE_PRESETS:
        raise ValueError(f"Unknown mode={mode!r}; valid modes: {sorted(DECODE_PRESETS)}")
    prompt_ids = engine.inf.build_prompt(prompt, max_new_tokens, think=think) if isinstance(prompt, str) else list(prompt)
    kind, kw = DECODE_PRESETS[mode]
    if kind == "stepwise":
        tok_ids, stats = generate_stepwise(engine, prompt_ids, max_new_tokens=max_new_tokens, seed=seed)
    elif kind == "eb_ssd":
        tok_ids, stats = generate_eb_ssd(engine, prompt_ids, max_new_tokens=max_new_tokens, seed=seed, **kw)
    else:
        tok_ids, stats = generate_gated_orderfree(engine, prompt_ids, max_new_tokens=max_new_tokens, seed=seed, **kw)
    return engine.inf.decode(tok_ids, skip_special_tokens=False), stats


# ============================================================================
# Ancestral Uniform-State Diffusion Sampler (Official DUO Posterior)
# ============================================================================

def sample_categorical(probs: torch.Tensor) -> torch.Tensor:
    """Gumbel-max draw matching official DUO sampler."""
    noise = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
    return (probs / noise).argmax(dim=-1)


def x0_distribution(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        return F.one_hot(logits.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
    if temperature != 1.0:
        logits = logits / temperature
    return F.softmax(logits, dim=-1)


def top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return probs
    ordered, index = probs.sort(dim=-1, descending=True)
    keep = (ordered.cumsum(dim=-1) - ordered) < top_p
    ordered = ordered * keep
    filtered = torch.zeros_like(probs).scatter_(-1, index, ordered)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def sample_uniform_posterior(
    x0_probs: torch.Tensor,
    xt: torch.Tensor,
    alpha_s: torch.Tensor,
    alpha_t: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Draw x_s ~ q(x_s | x_t, x0_probs) for the uniform-state forward process."""
    p_xt = torch.gather(x0_probs, -1, xt.unsqueeze(-1)).squeeze(-1)
    alpha_t = alpha_t.expand_as(p_xt).to(x0_probs.dtype)
    alpha_s = alpha_s.expand_as(p_xt).to(x0_probs.dtype)
    denominator = alpha_t * vocab_size * p_xt + (1.0 - alpha_t)

    sampled_x0 = sample_categorical(x0_probs)
    threshold = torch.rand_like(p_xt)

    alpha_ts = alpha_t / alpha_s
    uniform_prob = ((1.0 - alpha_ts) * (1.0 - alpha_s) / denominator).clamp(0.0, 1.0)
    keep_prob = ((alpha_t * vocab_size * p_xt + alpha_ts - alpha_t) / denominator).clamp(0.0, 1.0)
    uniform_draw = torch.randint(0, vocab_size, xt.shape, device=xt.device)
    keep_or_resample = torch.where((uniform_prob + keep_prob).clamp(max=1.0) > threshold, xt, sampled_x0)
    return torch.where(uniform_prob > threshold, uniform_draw, keep_or_resample)


@torch.no_grad()
def generate_ancestral(
    inf: BasilInference,
    prompt: str | list[int],
    *,
    max_new_tokens: int = 1024,
    steps_per_block: int = 32,
    temperature: float = 0.0,
    top_p: float = 1.0,
    greedy_final: bool = True,
    think: bool = True,
) -> tuple[str, HybridStats]:
    """Official DUO block-wise ancestral uniform-state diffusion sampler (`X0KVCache`, no CUDA graph required)."""
    t0 = time.time()
    stats = HybridStats()
    device = inf.device
    B_sz = inf.block_size
    prompt_ids = inf.build_prompt(prompt, max_new_tokens, think=think) if isinstance(prompt, str) else list(prompt)
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), inf.seq_len - p_len)
    if budget <= 0:
        return "", stats

    end_pos = p_len + budget
    max_len = ((end_pos + B_sz - 1) // B_sz) * B_sz
    x0 = torch.full((1, max_len), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    cache = X0KVCache()

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=device)
    use_f64 = inf.args.sampling_use_float64
    generated: list[int] = []

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if cache.length < lo:
            inf.extend_x0_cache(x0, lo, cache)
            stats.forward_passes += 1

        cols = torch.arange(lo, hi, device=device)
        valid = ((cols >= p_len) & (cols < end_pos)).unsqueeze(0)
        if not bool(valid.any()):
            continue

        xt = torch.where(valid, fresh_noise(inf, (1, B_sz)), x0[:, lo:hi])
        latent = None
        for step in range(steps_per_block):
            alpha_t = inf.noise.alpha_t(ts[step]).reshape(1, 1)
            alpha_s = inf.noise.alpha_t(ts[step + 1]).reshape(1, 1)
            if inf.loophole:
                hidden, latent = inf.block_hidden(xt, b, alpha_t, cache, latent=latent, return_latent=True)
            else:
                hidden = inf.block_hidden(xt, b, alpha_t, cache)
            stats.forward_passes += 1
            logits = inf.logits(hidden)
            probs = top_p_filter(x0_distribution(logits, temperature), top_p)
            if use_f64:
                probs = probs.to(torch.float64)
            if greedy_final and step == steps_per_block - 1:
                drawn = probs.argmax(dim=-1)
            else:
                drawn = sample_uniform_posterior(probs, xt, alpha_s, alpha_t, inf.vocab_size)
            xt = torch.where(valid, drawn, xt)
            stats.verify_iters += 1

        x0[:, lo:hi] = torch.where(valid, xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    stats.tokens = len(generated)
    stats.total_accepted = stats.tokens
    stats.elapsed_s = time.time() - t0
    return inf.decode(generated, skip_special_tokens=False), stats
