"""Unit tests for LoRA adapters, Control-Manifold-Locked SVD Polar Merge, and weight soup."""
import torch

from rl.lora import apply_lora, merged_state_dict
from rl.merge import is_control_tensor, svd_polar_merge, weight_soup
from rl.model import BasilConfig, BasilModel


def _tiny_model() -> BasilModel:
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
    return BasilModel(cfg)


def test_lora_apply_and_merge():
    model = _tiny_model()
    base_sd = {k: v.clone() for k, v in model.state_dict().items()}
    params = apply_lora(model, rank=8, alpha=16.0)
    assert len(params) == 4 * 4 * 2  # 4 layers * 4 targets * (A, B)

    # At init B=0, merged weights equal base weights identically
    sd0 = merged_state_dict(model)
    for k in base_sd:
        assert torch.allclose(sd0[k], base_sd[k], atol=1e-6)

    # Mutate B and verify adapters fold cleanly into base weights
    with torch.no_grad():
        for p in params[1::2]:
            p.fill_(0.05)
    sd1 = merged_state_dict(model)
    assert any(not torch.allclose(sd1[k], base_sd[k]) for k in base_sd)


def test_svd_polar_merge_locks_control_and_caps_radius():
    torch.manual_seed(0)
    keys = [
        "backbone.layers.2.attn_qkv.weight",
        "backbone.layers.2.mlp.0.weight",
        "backbone.layers.2.adaLN_modulation.weight",
        "backbone.loop_write.weight",
    ]
    shapes = [(192, 64), (128, 64), (384, 32), (64, 128)]
    experts = [{k: torch.randn(s) * (0.05 if i == 0 else 0.08) for k, s in zip(keys, shapes)} for i in range(3)]

    merged, stats = svd_polar_merge(
        experts, rank_fracs=[0.55, 0.35, 0.10], weights=[1.0, 0.55, 0.30], radius=0.95, lock_control=True
    )
    assert stats["n_svd_matrices"] == 2
    assert stats["n_locked_control"] == 2

    # Control tensors must exactly equal radius * anchor (expert 0)
    for k in keys:
        if is_control_tensor(k):
            assert torch.allclose(merged[k].float(), (0.95 * experts[0][k]).to(torch.bfloat16).float(), atol=1e-3)
        # Every tensor must respect the radial norm cap <= 0.95 * ||anchor_k||
        assert float(merged[k].float().norm()) <= 0.95 * float(experts[0][k].float().norm()) * 1.01

    # Weight soup check
    base = {k: torch.zeros(s) for k, s in zip(keys, shapes)}
    souped = weight_soup(base, experts[0], scale=0.75)
    assert torch.allclose(souped[keys[0]], 0.75 * experts[0][keys[0]], atol=1e-5)
