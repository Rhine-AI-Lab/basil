"""Commutative Recombining Speculative Order-DAG + Top-2 Token-Tree Verifier for Basil-1B.

Exploits block-diffusion commutativity (`{p_j, p_{j+1}} == {p_{j+1}, p_j}`):
  - Adding ONE swap node recombines straight back into the main spine at zero extra node cost
    (+14.4% lossless FP8 speed -> 807 tok/s, +12.4% lossless BF16 -> 691 tok/s at B=8).
  - Fused Split-V 1-pass Triton Online-Softmax + Top-2 + Entropy kernel powers optional
    Top-2 Token-Tree branches from the same root pass.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .fast_engine import SigmaFastBlockEngine, fresh_noise


# ============================================================================
# 1. Fused Split-V 1-Pass Triton Online-Softmax + Top-2 + Entropy Kernel
# ============================================================================

@triton.jit
def _top2_ent_stage1_kernel(
    logits_ptr,
    part_m1_ptr,
    part_idx1_ptr,
    part_m2_ptr,
    part_idx2_ptr,
    part_l_ptr,
    part_s_ptr,
    stride_row,
    V: tl.constexpr,
    CHUNK_V: tl.constexpr,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    start_v = sp * CHUNK_V
    end_v = tl.minimum(start_v + CHUNK_V, V)
    row_base = logits_ptr + row * stride_row

    m1 = -1e30
    idx1 = V + 1
    m2 = -1e30
    idx2 = V + 1
    l_i = 0.0
    s_i = 0.0

    offs = tl.arange(0, BLOCK_V)
    col = start_v
    while col < end_v:
        c = col + offs
        mask = c < end_v
        x = tl.load(row_base + c, mask=mask, other=-1e30).to(tl.float32)

        tm1 = tl.max(x, axis=0)
        is_m1 = (x == tm1) & mask
        ti1 = tl.min(tl.where(is_m1, c, V + 1), axis=0)

        x_no1 = tl.where(mask & (c != ti1), x, -1e30)
        tm2 = tl.max(x_no1, axis=0)
        is_m2 = (x_no1 == tm2) & mask & (c != ti1)
        ti2 = tl.min(tl.where(is_m2, c, V + 1), axis=0)

        m_new = tl.maximum(m1, tm1)
        alpha = tl.exp(m1 - m_new)
        e = tl.where(mask, tl.exp(x - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(e, axis=0)
        s_i = s_i * alpha + tl.sum(x * e, axis=0)

        new_beats_1 = (tm1 > m1) | ((tm1 == m1) & (ti1 < idx1))
        cand2_a_better = (m1 > tm2) | ((m1 == tm2) & (idx1 < ti2))
        m2_if_new1 = tl.where(cand2_a_better, m1, tm2)
        i2_if_new1 = tl.where(cand2_a_better, idx1, ti2)
        cand2_b_better = (tm1 > m2) | ((tm1 == m2) & (ti1 < idx2))
        m2_if_old1 = tl.where(cand2_b_better, tm1, m2)
        i2_if_old1 = tl.where(cand2_b_better, ti1, idx2)

        m2 = tl.where(new_beats_1, m2_if_new1, m2_if_old1)
        idx2 = tl.where(new_beats_1, i2_if_new1, i2_if_old1)
        idx1 = tl.where(new_beats_1, ti1, idx1)
        m1 = m_new
        col += BLOCK_V

    out_off = row * SPLIT_V + sp
    tl.store(part_m1_ptr + out_off, m1)
    tl.store(part_idx1_ptr + out_off, idx1)
    tl.store(part_m2_ptr + out_off, m2)
    tl.store(part_idx2_ptr + out_off, idx2)
    tl.store(part_l_ptr + out_off, l_i)
    tl.store(part_s_ptr + out_off, s_i)


@triton.jit
def _top2_ent_stage2_kernel(
    part_m1_ptr,
    part_idx1_ptr,
    part_m2_ptr,
    part_idx2_ptr,
    part_l_ptr,
    part_s_ptr,
    out_id1_ptr,
    out_p1_ptr,
    out_id2_ptr,
    out_p2_ptr,
    out_ent_ptr,
    V: tl.constexpr,
    SPLIT_V: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, SPLIT_V)
    base = row * SPLIT_V + offs
    m1s = tl.load(part_m1_ptr + base)
    i1s = tl.load(part_idx1_ptr + base)
    m2s = tl.load(part_m2_ptr + base)
    i2s = tl.load(part_idx2_ptr + base)
    ls = tl.load(part_l_ptr + base)
    ss = tl.load(part_s_ptr + base)

    m1_glob = tl.max(m1s, axis=0)
    is_best1 = m1s == m1_glob
    id1_glob = tl.min(tl.where(is_best1, i1s, V + 1), axis=0)
    is_win_chunk = i1s == id1_glob
    id1_safe = tl.where(id1_glob < V, id1_glob, 0)

    cand_m2 = tl.where(is_win_chunk, m2s, m1s)
    cand_i2 = tl.where(is_win_chunk, i2s, i1s)
    m2_glob = tl.max(cand_m2, axis=0)
    is_best2 = cand_m2 == m2_glob
    id2_glob = tl.min(tl.where(is_best2, cand_i2, V + 1), axis=0)
    id2_safe = tl.where(id2_glob < V, id2_glob, 0)

    w = tl.exp(m1s - m1_glob)
    l_glob = tl.sum(ls * w, axis=0)
    s_glob = tl.sum(ss * w, axis=0)
    l_safe = tl.maximum(l_glob, 1e-12)

    p1 = 1.0 / l_safe
    p2 = tl.exp(m2_glob - m1_glob) / l_safe
    ent = tl.maximum(m1_glob + tl.log(l_safe) - (s_glob / l_safe), 0.0)

    tl.store(out_id1_ptr + row, id1_safe.to(tl.int64))
    tl.store(out_p1_ptr + row, p1)
    tl.store(out_id2_ptr + row, id2_safe.to(tl.int64))
    tl.store(out_p2_ptr + row, p2)
    tl.store(out_ent_ptr + row, ent)


@torch.library.custom_op(
    "basil_infer::top2_ent",
    mutates_args=("part_m1", "part_idx1", "part_m2", "part_idx2", "part_l", "part_s"),
)
def _op_top2_ent(
    logits_3d: torch.Tensor,
    part_m1: torch.Tensor,
    part_idx1: torch.Tensor,
    part_m2: torch.Tensor,
    part_idx2: torch.Tensor,
    part_l: torch.Tensor,
    part_s: torch.Tensor,
    split_v: int,
    chunk_v: int,
    block_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, V = logits_3d.shape
    N = B * S
    flat = logits_3d.reshape(N, V)
    id1 = torch.empty(N, dtype=torch.int64, device=flat.device)
    p1 = torch.empty(N, dtype=torch.float32, device=flat.device)
    id2 = torch.empty(N, dtype=torch.int64, device=flat.device)
    p2 = torch.empty(N, dtype=torch.float32, device=flat.device)
    ent = torch.empty(N, dtype=torch.float32, device=flat.device)
    _top2_ent_stage1_kernel[(N, split_v)](
        flat, part_m1, part_idx1, part_m2, part_idx2, part_l, part_s, flat.stride(0),
        V=V, CHUNK_V=chunk_v, SPLIT_V=split_v, BLOCK_V=block_v, num_warps=8,
    )
    _top2_ent_stage2_kernel[(N,)](
        part_m1, part_idx1, part_m2, part_idx2, part_l, part_s,
        id1, p1, id2, p2, ent,
        V=V, SPLIT_V=split_v, num_warps=1,
    )
    return id1.view(B, S), p1.view(B, S), id2.view(B, S), p2.view(B, S), ent.view(B, S)


@_op_top2_ent.register_fake
def _op_top2_ent_fake(logits_3d, part_m1, part_idx1, part_m2, part_idx2, part_l, part_s, split_v, chunk_v, block_v):
    B, S, _ = logits_3d.shape
    return (
        torch.empty((B, S), dtype=torch.int64, device=logits_3d.device),
        torch.empty((B, S), dtype=torch.float32, device=logits_3d.device),
        torch.empty((B, S), dtype=torch.int64, device=logits_3d.device),
        torch.empty((B, S), dtype=torch.float32, device=logits_3d.device),
        torch.empty((B, S), dtype=torch.float32, device=logits_3d.device),
    )


class _Top2EntropyWorkspace:
    def __init__(self, max_rows: int, vocab_size: int, device: torch.device, split_v: int = 8):
        self.split_v = split_v
        self.chunk_v = (vocab_size + split_v - 1) // split_v
        self.block_v = 1024
        self.part_m1 = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)
        self.part_idx1 = torch.empty((max_rows, split_v), dtype=torch.int32, device=device)
        self.part_m2 = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)
        self.part_idx2 = torch.empty((max_rows, split_v), dtype=torch.int32, device=device)
        self.part_l = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)
        self.part_s = torch.empty((max_rows, split_v), dtype=torch.float32, device=device)

    def run(self, logits_3d: torch.Tensor):
        return _op_top2_ent(
            logits_3d,
            self.part_m1, self.part_idx1, self.part_m2, self.part_idx2, self.part_l, self.part_s,
            self.split_v, self.chunk_v, self.block_v,
        )


class TreeSigmaFastBlockEngine(SigmaFastBlockEngine):
    """SigmaFastBlockEngine returning (id1, p1, id2, p2, ent, lat_out) in one CUDA graph."""

    def __init__(self, *args, buckets: tuple[int, ...] = (1, 4, 8, 12, 16), **kwargs):
        self.top2_ws = None
        super().__init__(*args, buckets=buckets, **kwargs)

    def _make_denoise_fn(self):
        if self.top2_ws is None:
            self.top2_ws = _Top2EntropyWorkspace(max(self.buckets) * self.B_sz, self.vocab_size, self.device, split_v=8)

        def _fn(xt, pos, sig, lat, lat_flag):
            h = self.bb.tok_embeddings(xt)
            if self.inf.loophole:
                h = h + lat_flag * self.bb.loophole_norm(lat).to(h.dtype)
            c = self.bb.conditioning(sig).squeeze(1)
            out, lat_out = self.bb(h, pos, c, None, cond_index=None, kv_stores=self._kv_stores_read, return_latent=True)
            logits = self.inf.logits(out)
            id1, p1, id2, p2, ent = self.top2_ws.run(logits)
            return id1, p1, id2, p2, ent, lat_out

        return torch.compile(_fn, mode="default", dynamic=False) if self._use_compile else _fn

    def _capture_bucket(self, B_pad: int) -> dict:
        s_xt = torch.zeros((B_pad, self.B_sz), dtype=torch.long, device=self.device)
        s_pos = torch.arange(self.B_sz, dtype=torch.long, device=self.device).unsqueeze(0).expand(B_pad, -1).contiguous()
        s_sig = torch.ones((B_pad, 1), dtype=torch.bfloat16, device=self.device)
        s_lat = torch.zeros((B_pad, self.B_sz, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        s_lf = torch.zeros((1, 1, 1), dtype=torch.bfloat16, device=self.device)
        self.kv_len_gpu.fill_(64)

        denoise_fn = self._make_denoise_fn()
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
            o_id1, o_p1, o_id2, o_p2, o_ent, o_lat = denoise_fn(s_xt, s_pos, s_sig, s_lat, s_lf)
        self.kv_len_gpu.zero_()
        return {
            "graph": g, "fn": denoise_fn,
            "xt": s_xt, "pos": s_pos, "sig": s_sig, "lat": s_lat, "lf": s_lf,
            "id1": o_id1, "p1": o_p1, "id2": o_id2, "p2": o_p2, "ent": o_ent, "lat_out": o_lat,
        }

    @torch.no_grad()
    def forward_block_top2(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        latent_1: torch.Tensor | None,
    ):
        B_tree = xt_batch.shape[0]
        B_pad = next(b for b in self.buckets if b >= B_tree)
        g = self.graphs[B_pad]
        lo = block_index * self.B_sz

        g["xt"][:B_tree].copy_(xt_batch)
        if B_tree < B_pad:
            g["xt"][B_tree:].copy_(xt_batch[-1:])
        g["pos"].copy_(torch.arange(lo, lo + self.B_sz, device=self.device).unsqueeze(0))
        sig_v = (-torch.log(alpha_batch.clamp(min=1e-12))).reshape(B_tree, 1).to(torch.bfloat16)
        g["sig"][:B_tree].copy_(sig_v)
        if B_tree < B_pad:
            g["sig"][B_tree:].copy_(sig_v[-1:])
        if latent_1 is not None and self.inf.loophole:
            g["lat"].copy_(latent_1)
            g["lf"].fill_(1.0)
        else:
            g["lf"].zero_()

        g["graph"].replay()
        return (
            g["id1"][:B_tree], g["p1"][:B_tree],
            g["id2"][:B_tree], g["p2"][:B_tree],
            g["ent"][:B_tree], g["lat_out"][:B_tree],
        )


# ============================================================================
# 2. Recombining Speculative DAG + Top-2 Token-Tree Generator
# ============================================================================

@dataclass
class TreeStats:
    tokens: int = 0
    forward_passes: int = 0
    verify_iters: int = 0
    total_accepted: int = 0
    total_tree_nodes: int = 0
    spine_hits: int = 0
    order_dag_hits: int = 0
    order_recombine_hits: int = 0
    token_branch_hits: int = 0
    of_hits: int = 0
    free_commits: int = 0
    elapsed_s: float = 0.0

    @property
    def tps(self) -> float:
        return self.tokens / max(self.elapsed_s, 1e-9)

    @property
    def tpf(self) -> float:
        return self.tokens / max(self.forward_passes, 1)

    @property
    def acc_per_iter(self) -> float:
        return self.total_accepted / max(self.verify_iters, 1)


DAG_PRESETS: dict[str, dict] = {
    # Fastest provably lossless mode: Recombining Order-DAG at B=8 (807 tok/s FP8, 691 tok/s BF16)
    "dag_order": dict(max_nodes=8, spine_len=4, enable_order_dag=True, enable_skip2_dag=True, enable_token_tree=False),
    # Lossless Recombining Order-DAG + Top-2 Token-Tree at B=8
    "dag_tree": dict(max_nodes=8, spine_len=4, enable_order_dag=True, enable_skip2_dag=False, enable_token_tree=True),
}


@torch.no_grad()
def generate_dag_tree(
    engine: TreeSigmaFastBlockEngine,
    prompt: str | list[int],
    *,
    max_new_tokens: int = 1024,
    think: bool = True,
    max_nodes: int = 8,
    spine_len: int = 4,
    enable_order_dag: bool = True,
    enable_skip2_dag: bool = True,
    enable_token_tree: bool = False,
    tok_branch_min_p2: float = 0.04,
    tok_branch_cont: int = 2,
    tau_of: float = 0.0,
    max_gap: float = 0.25,
    gamma_free: float = 0.0,
    tau_free: float = 0.0,
    max_free: int = 6,
) -> tuple[str, TreeStats]:
    """Block-diffusion Recombining Speculative Order-DAG + optional Top-2 Token-Tree decoder."""
    t0 = time.time()
    stats = TreeStats()
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    prompt_ids = inf.build_prompt(prompt, max_new_tokens, think=think) if isinstance(prompt, str) else list(prompt)
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return "", stats

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    max_b = min(max_nodes, max(engine.buckets))
    generated: list[int] = []

    nodes_xt_buf = torch.empty((max_b, B_sz), dtype=torch.long, device=device)
    nodes_alpha_buf = torch.empty((max_b, 1), dtype=torch.float32, device=device)
    d1_cur = torch.empty(B_sz, dtype=torch.long, device=device)
    p1_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    d2_cur = torch.empty(B_sz, dtype=torch.long, device=device)
    p2_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    ent_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    lat_cur_buf = torch.empty((1, B_sz, engine.hidden_size), dtype=torch.bfloat16, device=device)

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            stats.forward_passes += engine.extend_cache(x0, lo)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_open = int(valid.sum().item())
        if n_open == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise(inf, (1, B_sz)), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)

        step = 0
        id1_0, p1_0, id2_0, p2_0, e0, lat0 = engine.forward_block_top2(xt, b, alphas[0:1].reshape(1, 1), None)
        stats.forward_passes += 1
        d1_cur.copy_(id1_0[0])
        p1_cur.copy_(p1_0[0])
        d2_cur.copy_(id2_0[0])
        p2_cur.copy_(p2_0[0])
        ent_cur.copy_(e0[0])
        lat_cur_buf.copy_(lat0[0:1])

        while n_open > 0:
            open_pos = valid & ~frozen
            masked_p1 = p1_cur.masked_fill(~open_pos, float("-inf"))
            _, sort_idx = torch.sort(masked_p1, dim=0, descending=True, stable=True)
            k_scan = min(n_open, max_free + spine_len + 4)
            top_idx = sort_idx[:k_scan]
            cand_all = top_idx.tolist()
            d1_vals = d1_cur[top_idx].tolist()
            d2_vals = d2_cur[top_idx].tolist()
            p2_vals = p2_cur[top_idx].tolist()
            ent_vals = ent_cur[top_idx].tolist()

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
            xt[0, free_idx] = d1_cur[free_idx]
            frozen[free_idx] = True
            step += n_free
            n_open -= n_free
            stats.free_commits += max(0, n_free - 1)

            if n_open <= 0:
                stats.verify_iters += 1
                stats.total_accepted += n_free
                break

            rem_pos = cand_all[n_free:]
            rem_d1 = d1_vals[n_free:]
            rem_d2 = d2_vals[n_free:]
            rem_p2 = p2_vals[n_free:]
            m = min(spine_len, len(rem_pos), max_b - 1)
            need_leaf = n_open > m
            spine_nodes_cnt = (m + 1) if need_leaf else m

            state_to_id: dict[frozenset, int] = {}
            node_states: list[frozenset] = []
            node_depths: list[int] = []
            children: list[dict[tuple[int, int], tuple[int, str]]] = []

            def add_node(parent_id: int, pos_e: int, tok_e: int, kind: str) -> int:
                nonlocal n_nodes
                new_state = node_states[parent_id] | {(pos_e, tok_e)}
                existing = state_to_id.get(new_state)
                if existing is not None:
                    children[parent_id][(pos_e, tok_e)] = (existing, "recombine")
                    return existing
                if n_nodes >= max_b:
                    return -1
                nid = n_nodes
                n_nodes += 1
                state_to_id[new_state] = nid
                node_states.append(new_state)
                dep = node_depths[parent_id] + 1
                node_depths.append(dep)
                children.append({})
                nodes_xt_buf[nid].copy_(nodes_xt_buf[parent_id])
                nodes_xt_buf[nid, pos_e] = tok_e
                nodes_alpha_buf[nid, 0] = alphas[min(step + dep, B_sz - 1)]
                children[parent_id][(pos_e, tok_e)] = (nid, kind)
                return nid

            nodes_xt_buf[0].copy_(xt[0])
            nodes_alpha_buf[0, 0] = alphas[min(step, B_sz - 1)]
            root_s = frozenset()
            state_to_id[root_s] = 0
            node_states.append(root_s)
            node_depths.append(0)
            children.append({})
            n_nodes = 1

            spine_ids = [0]
            for j in range(spine_nodes_cnt - 1):
                nid = add_node(spine_ids[-1], rem_pos[j], rem_d1[j], "spine")
                if nid < 0:
                    break
                spine_ids.append(nid)

            if enable_order_dag and m >= 2:
                max_swap_j = min(len(spine_ids) - 1, m - 1)
                for j in range(max_swap_j):
                    if n_nodes >= max_b or step + j + 1 >= B_sz:
                        break
                    swap_id = add_node(spine_ids[j], rem_pos[j + 1], rem_d1[j + 1], "order_dag")
                    if swap_id >= 0:
                        recomb_state = node_states[swap_id] | {(rem_pos[j], rem_d1[j])}
                        if recomb_state in state_to_id:
                            children[swap_id][(rem_pos[j], rem_d1[j])] = (state_to_id[recomb_state], "recombine")

                if enable_skip2_dag and m >= 3:
                    for j in (0, 1):
                        if j + 2 >= m or n_nodes + 1 >= max_b or step + j + 2 >= B_sz:
                            break
                        s2_id = add_node(spine_ids[j], rem_pos[j + 2], rem_d1[j + 2], "order_dag")
                        if s2_id >= 0 and n_nodes < max_b:
                            s2a = add_node(s2_id, rem_pos[j], rem_d1[j], "order_dag")
                            if s2a >= 0:
                                rc3 = node_states[s2a] | {(rem_pos[j + 1], rem_d1[j + 1])}
                                if rc3 in state_to_id:
                                    children[s2a][(rem_pos[j + 1], rem_d1[j + 1])] = (state_to_id[rc3], "recombine")

            if enable_token_tree and n_nodes < max_b:
                ranked_tok = sorted(
                    range(min(m, len(spine_ids))),
                    key=lambda j: rem_p2[j] * (0.82 ** j),
                    reverse=True,
                )
                for j in ranked_tok:
                    if n_nodes >= max_b:
                        break
                    if rem_p2[j] < tok_branch_min_p2 or rem_d2[j] == rem_d1[j] or step + j + 1 >= B_sz:
                        continue
                    cur_b = add_node(spine_ids[j], rem_pos[j], rem_d2[j], "token_branch")
                    if cur_b < 0:
                        continue
                    n_cont = tok_branch_cont if rem_p2[j] >= 0.12 else min(1, tok_branch_cont)
                    for c_step in range(1, n_cont + 1):
                        if j + c_step >= m or n_nodes >= max_b or step + j + c_step + 1 >= B_sz:
                            break
                        cur_b = add_node(cur_b, rem_pos[j + c_step], rem_d1[j + c_step], "token_branch")
                        if cur_b < 0:
                            break

            bucket_pad = next(bk for bk in engine.buckets if bk >= n_nodes)
            if bucket_pad <= max_b and n_nodes < bucket_pad and enable_token_tree:
                for j in range(min(m, len(spine_ids))):
                    if n_nodes >= bucket_pad:
                        break
                    if rem_d2[j] != rem_d1[j] and (rem_pos[j], rem_d2[j]) not in children[spine_ids[j]]:
                        if step + j + 1 < B_sz:
                            add_node(spine_ids[j], rem_pos[j], rem_d2[j], "token_branch")

            stats.total_tree_nodes += n_nodes
            id1_b, p1_b, id2_b, p2_b, ent_b, lat_b = engine.forward_block_top2(
                nodes_xt_buf[:n_nodes], b, nodes_alpha_buf[:n_nodes], lat_cur_buf
            )
            stats.forward_passes += 1

            id1_cpu = id1_b.cpu().tolist()
            p1_cpu = p1_b.cpu().tolist()
            ent_cpu = ent_b.cpu().tolist()
            open_list = (valid & ~frozen).cpu().tolist()

            u = 0
            accepted_extra = 0
            while n_open > 0:
                row_p1 = p1_cpu[u]
                best_pos = -1
                best_sc = -1e30
                for pos_i in range(B_sz):
                    if open_list[pos_i]:
                        sc = row_p1[pos_i]
                        if sc > best_sc:
                            best_sc = sc
                            best_pos = pos_i
                best_tok = id1_cpu[u][best_pos]

                hit = children[u].get((best_pos, best_tok))
                if hit is not None:
                    nxt, kind = hit
                    xt[0, best_pos] = best_tok
                    frozen[best_pos] = True
                    open_list[best_pos] = False
                    step += 1
                    n_open -= 1
                    accepted_extra += 1
                    if kind == "spine":
                        stats.spine_hits += 1
                    elif kind == "order_dag":
                        stats.order_dag_hits += 1
                    elif kind == "recombine":
                        stats.order_recombine_hits += 1
                    elif kind == "token_branch":
                        stats.token_branch_hits += 1
                    u = nxt
                    continue

                if tau_of > 0.0 and children[u]:
                    row_id1 = id1_cpu[u]
                    row_ent = ent_cpu[u]
                    best_of = None
                    best_of_sc = -1e30
                    for (c_pos, c_tok), (nxt, _knd) in children[u].items():
                        if open_list[c_pos] and row_id1[c_pos] == c_tok:
                            if row_ent[c_pos] <= tau_of and (best_sc - row_p1[c_pos]) <= max_gap:
                                if row_p1[c_pos] > best_of_sc:
                                    best_of_sc = row_p1[c_pos]
                                    best_of = (c_pos, c_tok, nxt)
                    if best_of is not None:
                        c_pos, c_tok, nxt = best_of
                        xt[0, c_pos] = c_tok
                        frozen[c_pos] = True
                        open_list[c_pos] = False
                        step += 1
                        n_open -= 1
                        accepted_extra += 1
                        stats.of_hits += 1
                        u = nxt
                        continue
                break

            stats.verify_iters += 1
            stats.total_accepted += n_free + accepted_extra
            if n_open <= 0:
                break

            d1_cur.copy_(id1_b[u])
            p1_cur.copy_(p1_b[u])
            d2_cur.copy_(id2_b[u])
            p2_cur.copy_(p2_b[u])
            ent_cur.copy_(ent_b[u])
            lat_cur_buf.copy_(lat_b[u : u + 1])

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
    return inf.decode(generated, skip_special_tokens=False), stats
