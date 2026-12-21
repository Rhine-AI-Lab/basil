"""Uniform-state noise schedule.

The log-linear schedule, the one Basil-1B trains with.
"""

import torch


class LogLinear(torch.nn.Module):
    """alpha_t = eps + (1 - eps)(1 - t), alpha'_t = -(1 - eps)."""

    def __init__(self, eps):
        super().__init__()
        self.eps = eps

    def forward(self, t):
        return self.alpha_prime_t(t), self.alpha_t(t)

    def alpha_t(self, t):
        return self.eps + (1 - self.eps) * (1 - t)

    def alpha_prime_t(self, t):
        return -(1 - self.eps) * torch.ones_like(t)


_SCHEDULES = {"log-linear": LogLinear}


def build_noise(kind: str, eps: float) -> LogLinear:
    if kind not in _SCHEDULES:
        raise ValueError(f"unknown noise type {kind!r}, expected one of {sorted(_SCHEDULES)}")
    return _SCHEDULES[kind](eps)
