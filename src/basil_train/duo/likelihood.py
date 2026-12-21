"""Log-likelihood of a continuation under a DUO block-diffusion model.

A diffusion model has no token-by-token likelihood, so multiple-choice
benchmarks (scored by comparing `log p(option | context)`) need an estimate.
The standard one for diffusion LMs -- LLaDA's lm-eval harness, with 128
samples -- is a Monte-Carlo estimate of the model's own ELBO, a lower bound on
`log p`. Here that is exactly the training objective: `DuoDiT.forward` returns
each scored token's DUO ELBO term, so

    log p(continuation | context) >= -E_{t, x_t} [ sum of the continuation's terms ]

averaged over `samples` draws of a time per block and a corruption.

Layout, per pair: the context is left-padded so the continuation starts a
block. The context then sits in clean earlier blocks -- block diffusion's own
factorization, p(continuation blocks | earlier blocks), and how SFT aligned its
prompts: their left pad is part of the document, as here -- and only the
continuation is scored. The pad completing the continuation's last block is
alignment pad, corrupted with the continuation as training corrupts it
(`duo.packing`), but left out of the sum. Times are
stratified per block across the samples (sample k's time lies in its own
1/samples slice), which lowers the variance at no cost. An overlong context
is cut from the left.
"""

import torch

from basil_train.duo.packing import IGNORE_INDEX


class ElboScorer:
    """Monte-Carlo ELBO estimates of `log p(continuation | context)`."""

    def __init__(self, model, *, pad_id: int, samples: int = 128,
                 batch_tokens: int = 131072, device="cuda"):
        if samples < 1:
            raise ValueError(f"samples must be >= 1, got {samples}")
        self.model = model.eval()
        self.args = model.model_args
        self.block_size = self.args.block_size
        self.max_seq_len = self.args.max_seq_len
        self.pad_id = int(pad_id)
        self.samples = int(samples)
        self.batch_tokens = int(batch_tokens)
        self.device = torch.device(device)

    def layout(self, context: list[int], continuation: list[int]):
        """`(tokens, scored, noised)` for one pair: the continuation starts a
        block and its last block is completed with alignment pad (noised, not
        scored); the context is cut from the left to fit."""
        bs = self.block_size
        if not continuation:
            raise ValueError("an empty continuation has no likelihood to estimate")
        tail = -len(continuation) % bs
        room = self.max_seq_len - len(continuation) - tail
        if room < 0:
            raise ValueError(f"a {len(continuation)}-token continuation does not fit "
                             f"{self.max_seq_len} positions")
        context = context[len(context) - min(len(context), room - room % bs):]
        lead = -len(context) % bs
        tokens = [self.pad_id] * lead + context + continuation + [self.pad_id] * tail
        start = lead + len(context)
        scored = [False] * start + [True] * len(continuation) + [False] * tail
        noised = [False] * start + [True] * (len(continuation) + tail)
        return tokens, scored, noised

    def stratified_t(self, n_blocks: int) -> torch.Tensor:
        """`(samples, n_blocks)` times: per block, one in each 1/samples slice,
        shuffled across samples; with the model's own floor at `sampling_eps`."""
        k = self.samples
        slices = torch.rand(n_blocks, k, device=self.device).argsort(dim=1).float()
        t = (slices + torch.rand(n_blocks, k, device=self.device)) / k
        lo = self.args.sampling_eps
        return ((1.0 - lo) * t + lo).T.contiguous()

    @torch.no_grad()
    def nelbo(self, tokens: torch.Tensor, scored: torch.Tensor, t_blocks: torch.Tensor,
              noised: torch.Tensor | None = None):
        """Per-row sum of the scored tokens' ELBO terms (nats) for rows of one
        length, at the given per-block times. `noised` (default: `scored`) is
        the corrupted region."""
        if noised is None:
            noised = scored
        labels = torch.where(scored, tokens, torch.full_like(tokens, IGNORE_INDEX))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(tokens, labels=labels, diffusion_mask=noised,
                             t_blocks=t_blocks)
        terms = out["per_token_loss"].float() / out["token_weights"].float().clamp_min(1e-30)
        return torch.where(scored, terms, 0.0).sum(dim=1)

    @torch.no_grad()
    def score(self, pairs, progress=None) -> list[float]:
        """Estimated `log p(continuation | context)` per `(context, continuation)`
        pair of token lists. Pairs of the same laid-out length share forwards;
        `progress(n)` is called as pairs finish."""
        laid = [self.layout(c, x) for c, x in pairs]
        by_length: dict[int, list[int]] = {}
        for index, (tokens, *_) in enumerate(laid):
            by_length.setdefault(len(tokens), []).append(index)
        scores = [0.0] * len(pairs)
        for length, members in sorted(by_length.items()):
            rows_per_forward = max(1, self.batch_tokens // length)
            n_blocks = length // self.block_size
            # Every pair's samples, pair-major: rows [i*k, (i+1)*k) are pair i's.
            tokens, scored, noised = (
                torch.tensor([laid[i][field] for i in members], device=self.device)
                .repeat_interleave(self.samples, dim=0)
                for field in range(3)
            )
            t_blocks = torch.cat([self.stratified_t(n_blocks) for _ in members])
            totals = torch.empty(len(tokens), device=self.device)
            for lo in range(0, len(tokens), rows_per_forward):
                hi = lo + rows_per_forward
                totals[lo:hi] = self.nelbo(tokens[lo:hi], scored[lo:hi], t_blocks[lo:hi],
                                           noised[lo:hi])
            per_pair = totals.view(len(members), self.samples).mean(dim=1).tolist()
            for i, value in zip(members, per_pair):
                scores[i] = -value
            if progress is not None:
                progress(len(members))
        return scores
