"""DiT under uniform-state block diffusion on packed rows.

A flavor is the architecture (geometry plus a default `loop_layers`); the rest
of the run comes from the config.
"""

from .args import DuoDiTModelArgs
from .model import build_duodit_loss, DuoDiT

__all__ = ["DuoDiT", "DuoDiTModelArgs", "build_duodit_loss", "duodit_args"]

duodit_args = {
    # Tests and smoke runs only.
    "debug": DuoDiTModelArgs(
        dim=128, n_layers=4, n_heads=4, cond_dim=64, loop_layers=[1, 2],
    ),
    # Basil-1B: 1.00B parameters, 2048 x 14 blocks with head_dim 64, looping
    # blocks 2..6. Executed depth during training is 9 + 5 * 2.5 = 21.5 blocks
    # in expectation (S ~ U{1..4}); decoding at 4 loops runs 29.
    "1b_w2048": DuoDiTModelArgs(
        dim=2048, n_layers=14, n_heads=32, cond_dim=128,
        loop_layers=list(range(2, 7)),
    ),
}
