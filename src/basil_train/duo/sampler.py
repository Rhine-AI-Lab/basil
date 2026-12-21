"""Block-wise decoding for uniform-state block diffusion: ancestral and confidence.

The uniform-state posterior (`sample_uniform_posterior`) is not compiled:
shapes here change with the active block, which is exactly the pattern that hits
dynamo's recompile limit.

Both decoders are semi-autoregressive, which is what `duo.mask` prescribes:
`xt` block `b` attends to `x0` blocks strictly before it and to nothing of `xt`
outside its own block, so blocks resolve left to right. Each block is denoised
over several passes, then committed into the clean stream the next block reads.

Those same visibility rules make the decode cached. A pass queries only the
live block's positions against its own keys plus the clean prefix, and the
clean prefix is fixed for the whole block (`x0` never attends to `xt` and its
conditioning is pinned at sigma zero), so `X0KVCache` builds the prefix once
per block rather than once per pass.

    generate        ancestral: every open position redrawn from the posterior
                    q(x_s | x_t, x0_hat) at every pass, over `steps_per_block`
                    passes; argmax on the last pass under `greedy_final`.
    generate_l2r    confidence: each pass commits the `commit_k` open
                    positions the model is surest of, clamped from then on.

Prompts are taken as given: build them with `DuoInference.build_prompt`, which
applies the run's prompt alignment.
"""

import torch
import torch.nn.functional as F

from basil_train.duo.inference import X0KVCache


def sample_categorical(probs: torch.Tensor) -> torch.Tensor:
    """Gumbel-max draw rather than multinomial."""
    noise = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
    return (probs / noise).argmax(dim=-1)


def sample_uniform_posterior(
    x0_probs: torch.Tensor,
    xt: torch.Tensor,
    alpha_s: torch.Tensor,
    alpha_t: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Draw `x_s ~ q(x_s | x_t, x_0_probs)` for the uniform forward process.

    A three-way Gumbel choice -- resample uniform, keep `x_t`, take the
    model's `x_0` draw -- with thresholds

        uniform = (1 - alpha_t/alpha_s)(1 - alpha_s) / Z
        keep    = (alpha_t V p(x_t) + alpha_t/alpha_s - alpha_t) / Z
        Z       = alpha_t V p(x_t) + 1 - alpha_t

    in a fixed priority order, so the same thresholds pick the same branch.
    `alpha_s`/`alpha_t` broadcast against `xt`.
    """
    p_xt = torch.gather(x0_probs, -1, xt.unsqueeze(-1)).squeeze(-1)
    alpha_t = alpha_t.expand_as(p_xt).to(x0_probs.dtype)
    alpha_s = alpha_s.expand_as(p_xt).to(x0_probs.dtype)
    denominator = alpha_t * vocab_size * p_xt + (1 - alpha_t)

    sampled_x0 = sample_categorical(x0_probs)
    threshold = torch.rand_like(p_xt)

    alpha_ts = alpha_t / alpha_s
    uniform_prob = ((1 - alpha_ts) * (1 - alpha_s) / denominator).clamp(0.0, 1.0)
    keep_prob = (
        (alpha_t * vocab_size * p_xt + alpha_ts - alpha_t) / denominator
    ).clamp(0.0, 1.0)
    uniform_draw = torch.randint(0, vocab_size, xt.shape, device=xt.device)
    keep_or_resample = torch.where(
        (uniform_prob + keep_prob).clamp(max=1.0) > threshold, xt, sampled_x0
    )
    return torch.where(uniform_prob > threshold, uniform_draw, keep_or_resample)


def fresh_noise(inference, shape: torch.Size) -> torch.Tensor:
    """A block at maximum corruption: independent uniform draws."""
    return torch.randint(0, inference.vocab_size, shape, device=inference.device)


def block_pass(inference, xt_block, block_index, alpha_t, cache, latent):
    """One denoising pass's hidden states, and the latent for the next pass.

    Loopholing carries the previous pass's latent into this one; it starts at
    `None` on a block's first pass (adds nothing, as in training) and is
    reset per block. A checkpoint without the loophole carries no latent.
    """
    if not inference.loophole:
        return inference.block_hidden(xt_block, block_index, alpha_t, cache), None
    return inference.block_hidden(
        xt_block, block_index, alpha_t, cache,
        latent=latent, return_latent=True,
    )


def x0_distribution(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """The model's x0 distribution at `temperature`.

    `temperature = 0` is the T -> 0+ limit of the softmax, a point mass on the
    argmax, spelled out because `logits / 0` softmaxes to nan. It is a point
    mass on the x0 prediction, not a greedy commit: the posterior still runs
    against it.
    """
    if temperature == 0.0:
        return F.one_hot(logits.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
    if temperature != 1.0:
        logits = logits / temperature
    return F.softmax(logits, dim=-1)


def top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Renormalize onto the smallest token set whose mass reaches `top_p`.

    Nucleus sampling (Holtzman et al., 2020), applied to `x0_probs` before the
    posterior: the posterior reads `p(x_t)` out of the same distribution it
    samples `x_0` from, so truncating there keeps its three branch
    probabilities a partition. Free at `top_p = 1.0`.
    """
    if top_p >= 1.0:
        return probs
    ordered, index = probs.sort(dim=-1, descending=True)
    # Everything strictly before the threshold, plus the token that crosses it,
    # so the top token survives even when its mass alone exceeds `top_p`.
    keep = (ordered.cumsum(dim=-1) - ordered) < top_p
    ordered = ordered * keep
    filtered = torch.zeros_like(probs).scatter_(-1, index, ordered)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def _budgets(prompts, max_new_tokens, stop_strings):
    batch = len(prompts)
    if isinstance(max_new_tokens, int):
        budgets = [max_new_tokens] * batch
    else:
        budgets = [int(value) for value in max_new_tokens]
        if len(budgets) != batch:
            raise ValueError("max_new_tokens must have one value per prompt")
    if any(value < 0 for value in budgets):
        raise ValueError("max_new_tokens values must be non-negative")
    if stop_strings is None:
        stop_strings = [[] for _ in prompts]
    elif len(stop_strings) != batch:
        raise ValueError("stop_strings must have one value per prompt")
    return budgets, stop_strings


class _Decode:
    """The block loop both decoders share: rows, budgets, the clean cache,
    committing a finished block, and retiring finished rows."""

    def __init__(self, inference, prompts, max_new_tokens, stop_on_eos, stop_strings):
        self.inference = inference
        device = inference.device
        self.seq_len, self.block_size = inference.seq_len, inference.block_size
        budgets, self.stop_strings = _budgets(prompts, max_new_tokens, stop_strings)
        self.stop_on_eos = stop_on_eos
        self.lengths = torch.tensor([len(p) for p in prompts], device=device)
        if int(self.lengths.max()) + 1 > self.seq_len:
            raise ValueError("a prompt fills the row; build_prompt should have trimmed")
        self.ends = torch.minimum(
            self.lengths + torch.tensor(budgets, device=device),
            torch.full_like(self.lengths, self.seq_len),
        )
        self.x0 = inference.pad_rows(prompts)
        self.columns = torch.arange(self.seq_len, device=device).unsqueeze(0)
        # A position is answerable if it is past its row's prompt and inside
        # its budget, so rows with different prompt lengths start in different
        # blocks; the per-block `valid` mask absorbs that.
        self.active_original = torch.arange(len(prompts), device=device)
        self.answers: list[list[int]] = [[] for _ in prompts]
        self.cache = X0KVCache()

    def blocks(self):
        """`(b, block_slice, valid_block, xt_block)` per block to decode."""
        first_block = int(self.lengths.min()) // self.block_size
        for b in range(first_block, self.inference.n_blocks):
            if self.active_original.numel() == 0:
                return
            lo, hi = b * self.block_size, (b + 1) * self.block_size
            in_block = (self.columns >= lo) & (self.columns < hi)
            answerable = (
                (self.columns >= self.lengths.unsqueeze(1))
                & (self.columns < self.ends.unsqueeze(1))
            )
            valid = answerable & in_block
            if not bool(valid.any()):
                continue
            # Bring the clean cache up to this block's start; a skipped block
            # is picked up here in the same sweep.
            self.inference.extend_x0_cache(self.x0, lo, self.cache)
            block_slice = slice(lo, hi)
            valid_block = valid[:, block_slice]
            xt_block = torch.where(
                valid_block,
                fresh_noise(self.inference, valid_block.shape),
                self.x0[:, block_slice],
            )
            yield b, block_slice, valid_block, xt_block
            if self.active_original.numel() == 0:
                return

    def commit(self, block_slice, valid_block, xt_block) -> None:
        """Write the block into the clean stream, extend each row's answer, and
        retire rows that hit the stop token, a stop string or their budget."""
        lo, hi = block_slice.start, block_slice.stop
        self.x0[:, block_slice] = torch.where(valid_block, xt_block, self.x0[:, block_slice])
        stop_id = self.inference.stop_id
        finished = []
        length_rows = self.lengths.tolist()
        end_rows = self.ends.tolist()
        committed_block = self.x0[:, block_slice].tolist()
        for local, original in enumerate(self.active_original.tolist()):
            start = max(length_rows[local], lo)
            stop = min(end_rows[local], hi)
            committed = committed_block[local][start - lo:stop - lo]
            saw_stop = self.stop_on_eos and stop_id in committed
            if saw_stop:
                committed = committed[:committed.index(stop_id)]
            self.answers[original].extend(committed)
            textual_stop = False
            if self.stop_strings[original]:
                text = self.inference.decode(self.answers[original])
                textual_stop = any(
                    marker and marker in text for marker in self.stop_strings[original]
                )
            finished.append(saw_stop or textual_stop or stop >= end_rows[local])

        keep_python = [i for i, done in enumerate(finished) if not done]
        if len(keep_python) == len(finished):
            return
        keep = torch.tensor(keep_python, dtype=torch.long, device=self.inference.device)
        self.x0 = self.x0.index_select(0, keep)
        self.lengths = self.lengths.index_select(0, keep)
        self.ends = self.ends.index_select(0, keep)
        self.active_original = self.active_original.index_select(0, keep)
        self.cache = self.cache.select(keep) if keep_python else self.cache

    def result(self) -> list[list[int]]:
        pad = self.inference.pad_id
        for row in self.answers:
            while row and row[-1] == pad:
                row.pop()
        return self.answers


@torch.no_grad()
def generate(
    inference,
    prompts: list[list[int]],
    *,
    max_new_tokens: int | list[int] = 256,
    steps_per_block: int = 16,
    temperature: float = 1.0,
    top_p: float = 1.0,
    greedy_final: bool = True,
    stop_on_eos: bool = True,
    stop_strings: list[list[str]] | None = None,
) -> list[list[int]]:
    """Ancestral decode. Returns the answer tokens only, cut at the stop token.

    Per block: the open positions start as uniform random tokens, then
    `steps_per_block` passes on `t = linspace(1, 0)`, each drawing every open
    position from the uniform posterior `q(x_s | x_t, x0_hat)` with
    `x0_hat ~ softmax(logits / T)` (top-p filtered, promoted to float64 under
    `sampling_use_float64`). `greedy_final` takes the argmax of `x0_hat` on
    the last pass instead of one more posterior draw -- the posterior's last
    step is still stochastic, so the argmax is the better read of the same
    distribution. Rows stop at `<|im_end|>`, a stop string, or their budget,
    and finished rows leave the batch.
    """
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must lie in (0, 1], got {top_p}")
    if not prompts:
        return []
    decode = _Decode(inference, prompts, max_new_tokens, stop_on_eos, stop_strings)
    use_float64 = inference.args.sampling_use_float64
    for b, block_slice, valid_block, xt_block in decode.blocks():
        # t runs 1 -> 0: alpha(1) = noise_eps up to alpha(0) = 1.
        ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=inference.device)
        latent = None
        for step in range(steps_per_block):
            alpha_t = inference.noise.alpha_t(ts[step]).reshape(1, 1)
            alpha_s = inference.noise.alpha_t(ts[step + 1]).reshape(1, 1)
            hidden, latent = block_pass(
                inference, xt_block, b, alpha_t, decode.cache, latent
            )
            logits = inference.logits(hidden)
            # As original Duo: the distribution comes out of the bf16 path,
            # then is promoted for the posterior arithmetic.
            probs = top_p_filter(x0_distribution(logits, temperature), top_p)
            if use_float64:
                probs = probs.to(torch.float64)
            if greedy_final and step == steps_per_block - 1:
                drawn = probs.argmax(dim=-1)
            else:
                drawn = sample_uniform_posterior(
                    probs, xt_block, alpha_s, alpha_t, inference.vocab_size
                )
            xt_block = torch.where(valid_block, drawn, xt_block)
        decode.commit(block_slice, valid_block, xt_block)
    return decode.result()


@torch.no_grad()
def generate_l2r(
    inference,
    prompts: list[list[int]],
    *,
    max_new_tokens: int | list[int] = 256,
    score: str = "top1",
    commit_k: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop_on_eos: bool = True,
    stop_strings: list[list[str]] | None = None,
) -> list[list[int]]:
    """Confidence-ordered decode: each pass commits the surest open positions.

    Each pass runs the live block once, scores every open position, and
    commits the top `commit_k`, which then stay clamped for the rest of the
    block. The `commit_k` picks of one pass are read off that pass's single
    forward, so they do not condition on each other. Alpha follows
    `linspace(1, 0, ceil(block_size / k) + 1)`, one step per pass, so the
    schedule tracks the fraction of the block settled. Clamping is legitimate
    under the uniform process: at a shared block-level alpha each position is
    independently kept or replaced, so a partly settled block read under one
    nominal alpha is the training marginal.

    `score` is what "surest" means, over the same forward at no extra cost:
    "top1" (the largest probability, LLaDA-style; default), "margin" (p1 - p2)
    or "entropy" (negative entropy).

    Confidence is always read from the model's own T = 1 softmax; `temperature`
    only decides the committed token -- argmax at 0 (default), else a draw at T
    through `top_p`. Ranking on the tempered distribution would tie every score
    as T -> 0 and silently turn this into left-to-right decoding.
    """
    if score not in ("top1", "margin", "entropy"):
        raise ValueError(f"score must be 'top1', 'margin' or 'entropy', got {score!r}")
    commit_k = int(commit_k)
    if commit_k < 1:
        raise ValueError(f"commit_k must be >= 1, got {commit_k}")
    if not prompts:
        return []
    decode = _Decode(inference, prompts, max_new_tokens, stop_on_eos, stop_strings)
    device, block_size = inference.device, inference.block_size
    use_float64 = inference.args.sampling_use_float64
    for b, block_slice, valid_block, xt_block in decode.blocks():
        n_passes = (block_size + commit_k - 1) // commit_k
        ts = torch.linspace(1.0, 0.0, n_passes + 1, device=device)
        frozen = torch.zeros_like(valid_block)
        row_index = torch.arange(xt_block.shape[0], device=device)
        latent = None
        for step in range(n_passes):
            open_positions = valid_block & ~frozen
            if not bool(open_positions.any()):
                break
            alpha_t = inference.noise.alpha_t(ts[step]).reshape(1, 1)
            hidden, latent = block_pass(
                inference, xt_block, b, alpha_t, decode.cache, latent
            )
            logits = inference.logits(hidden)
            probs = F.softmax(logits, dim=-1)
            if use_float64:
                probs = probs.to(torch.float64)
            if temperature == 0.0:
                drawn = probs.argmax(dim=-1)
            else:
                draw_probs = (
                    probs if temperature == 1.0
                    else x0_distribution(logits, temperature).to(probs.dtype)
                )
                draw_probs = top_p_filter(draw_probs, top_p)
                drawn = torch.multinomial(
                    draw_probs.reshape(-1, draw_probs.shape[-1]), 1
                ).reshape(draw_probs.shape[:-1])

            if score == "top1":
                scores = probs.max(dim=-1).values.to(torch.float32)
            elif score == "margin":
                top2 = probs.topk(2, dim=-1).values
                scores = (top2[..., 0] - top2[..., 1]).to(torch.float32)
            else:
                scores = (
                    (probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                ).to(torch.float32)
            # Closed columns lose to every open one: -inf rather than a
            # constant, because negative entropy runs down to -log V. -inf
            # also marks picks that were padding (fewer than k open).
            masked = scores.masked_fill(~open_positions, float("-inf"))
            top_values, top_cols = masked.topk(min(commit_k, block_size), dim=1)
            real = torch.isfinite(top_values)
            commit_mask = torch.zeros_like(valid_block)
            rows = row_index.unsqueeze(1).expand_as(top_cols)
            commit_mask[rows[real], top_cols[real]] = True
            xt_block = torch.where(commit_mask, drawn, xt_block)
            frozen = frozen | commit_mask
        decode.commit(block_slice, valid_block, xt_block)
    return decode.result()
