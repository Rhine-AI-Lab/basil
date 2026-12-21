"""Unit tests for block-diffusion mask, DUO-ELBO (PyTorch & Triton parity), and tiny BasilModel forward/backward."""
import pytest
import torch

from rl.duo_loss import duo_loss, pytorch_duo_loss, triton_duo_loss, triton_is_available
from rl.mask import build_dense_mask, doc_ids_to_positions
from rl.model import IGNORE_INDEX, BasilConfig, BasilModel
from rl.train_tsd import topk_jsd_loss


def test_mask_and_positions():
    doc_ids = torch.tensor([[0, 0, 0, 1, 1]])
    pos = doc_ids_to_positions(doc_ids)
    assert pos.tolist() == [[0, 1, 2, 0, 1]]

    mask = build_dense_mask(seq_len=8, block_size=4, batch_size=1, device=torch.device("cpu"))
    assert mask.shape == (1, 1, 16, 16)
    # xt block 0 (indices 8..11) sees xt block 0 only, NOT clean block 0 (indices 0..3)
    assert not mask[0, 0, 8, 0].item()
    assert mask[0, 0, 8, 11].item()
    # xt block 1 (indices 12..15) sees clean block 0 (0..3) and xt block 1 (12..15), NOT clean block 1 (4..7)
    assert mask[0, 0, 12, 0].item()
    assert not mask[0, 0, 12, 4].item()
    assert mask[0, 0, 12, 15].item()


def test_tiny_model_duo_elbo_and_tsd_forward_backward():
    torch.manual_seed(7)
    cfg = BasilConfig(
        vocab_size=128,
        dim=64,
        n_layers=4,
        n_heads=4,
        cond_dim=32,
        mlp_ratio=2,
        block_size=8,
        max_seq_len=64,
        use_flex_attention=False,
        loop_layers=[1, 2],
        loop_train_max_loops=2,
        loop_inference_loops=2,
        loophole=True,
    )
    model = BasilModel(cfg)
    model.eval()

    tokens = torch.randint(4, 128, (2, 16))
    labels = tokens.clone()
    labels[:, :8] = IGNORE_INDEX
    dmask = torch.zeros_like(tokens, dtype=torch.bool)
    dmask[:, 8:] = True

    out = model.forward_duo_elbo(tokens, labels=labels, diffusion_mask=dmask)
    loss = out["loss"]
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    # TSD forward_noisy_logits + topk_jsd_loss
    model.zero_grad()
    xt = tokens.clone()
    xt[:, 8:] = torch.randint(4, 128, (2, 8))
    ab = torch.tensor([[1.0, 0.5], [1.0, 0.5]])
    lg = model.forward_noisy_logits(tokens, xt, ab, dmask)
    assert lg.shape == (16, 128)
    lsm = torch.log_softmax(lg, dim=-1)
    tp_k, ti_k = lsm.detach().exp().topk(8, dim=-1)
    jsd = topk_jsd_loss(lsm, tp_k, ti_k, jsd_beta=0.5)
    assert jsd.item() < 1e-5  # Identical teacher & student -> JSD == 0


@pytest.mark.skipif(not (torch.cuda.is_available() and triton_is_available()), reason="Requires CUDA + Triton")
def test_triton_vs_pytorch_duo_loss_parity():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    logits = torch.randn(16, 256, device=dev, dtype=torch.float32, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    xt = torch.randint(0, 256, (16,), device=dev)
    x0 = torch.randint(0, 256, (16,), device=dev)
    alpha = torch.rand(16, device=dev) * 0.9 + 0.05
    dalpha = torch.full_like(alpha, -0.999)
    valid = torch.ones(16, device=dev, dtype=torch.bool)

    l_tri = triton_duo_loss(logits, xt, x0, alpha, dalpha, valid)
    l_py = pytorch_duo_loss(logits_ref, xt, x0, alpha, dalpha, valid)
    assert torch.allclose(l_tri, l_py, atol=1e-4, rtol=1e-4)

    l_tri.sum().backward()
    l_py.sum().backward()
    assert torch.allclose(logits.grad, logits_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(duo_loss(logits.detach(), xt, x0, alpha, dalpha, valid), l_tri.detach(), atol=1e-5)
