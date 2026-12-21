"""Unit tests for Clipped GDSD objectives, LOO/GRPO advantages, and length-normalized trust regions."""
import torch

from rl.gdsd import advantages, gdsd_loss


def test_advantages_loo_and_grpo():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    a_loo = advantages(r, group=4, kind="loo")
    assert torch.allclose(a_loo[:4], torch.tensor([1.0, -1 / 3, -1 / 3, -1 / 3]), atol=1e-5)
    assert torch.allclose(a_loo[4:], torch.zeros(4), atol=1e-6)

    a_grpo = advantages(r, group=4, kind="grpo")
    assert torch.allclose(a_grpo[:4], torch.tensor([0.75, -0.25, -0.25, -0.25]), atol=1e-5)


def test_gdsd_length_normalized_clip_and_kl():
    s_old = torch.zeros((2, 2))
    s_ref = torch.zeros((2, 2))
    # Row 0 has length 200 (band = [log(0.8), log(1.2)]), row 1 has length 400 (2x wider band)
    n_tok = torch.tensor([200.0, 400.0])
    s_theta = torch.tensor([[0.30, 0.30], [0.30, 0.30]], requires_grad=True)
    adv = torch.tensor([1.0, -1.0])

    loss, stats = gdsd_loss(
        s_theta,
        s_old,
        adv,
        psi=1.0,
        n_scored=300.0,
        eps_low=0.2,
        eps_high=0.2,
        s_ref=s_ref,
        beta=0.167,
        kl_mode="per_token",
        n_tok=n_tok,
        clip_len_ref=200.0,
        n_rows=2.0,
    )
    # 0.30 > log(1.2) ~ 0.1823 (row 0 clipped), but 0.30 < 2 * log(1.2) ~ 0.3646 (row 1 not clipped)
    assert abs(stats["clipfrac"] - 0.5) < 1e-6
    assert abs(stats["clipfrac_pos"] - 1.0) < 1e-6
    assert abs(stats["clipfrac_neg"] - 0.0) < 1e-6
    assert stats["kl"] > 0.0
    loss.backward()
    assert s_theta.grad is not None and torch.isfinite(s_theta.grad).all()
