import pytest
import torch

from models.encoder import TwoAxisEncoder
from models.transformer import MultiHeadAttention, RotaryEmbedding

P, C, T = 16, 6, 12


def small(order="time_first", **kw):
    torch.manual_seed(0)
    return TwoAxisEncoder(n_channels=C, d_model=32, n_heads=4, n_layers=2, order=order, **kw).eval()


@pytest.fixture
def x():
    return torch.randn(3, C, T * P, generator=torch.Generator().manual_seed(1))


def test_output_shape(x):
    assert small()(x).shape == (3, C, T, 32)
    assert small()(x.reshape(3, C, T, P)).shape == (3, C, T, 32)   # already patched input


@pytest.mark.parametrize("order", ["time_first", "channel_first"])
@pytest.mark.parametrize("k", [0, 5, T - 1])
def test_causal_future_patches_do_not_change_the_past(x, order, k):
    """Changing patches k+1.. on ANY channel must leave outputs at patches 0..k unchanged."""
    enc = small(order)
    x2 = x.clone()
    x2[..., (k + 1) * P:] = torch.randn_like(x2[..., (k + 1) * P:]) * 10
    with torch.no_grad():
        z, z2 = enc(x), enc(x2)
    assert torch.allclose(z[:, :, :k + 1], z2[:, :, :k + 1], atol=1e-5)
    if k < T - 1:
        assert not torch.allclose(z[:, :, k + 1:], z2[:, :, k + 1:])   # the future did change


def test_channels_mix_within_a_patch(x):
    """Changing one channel at patch t changes the other channels' outputs at patch t."""
    enc = small()
    x2 = x.clone()
    x2[:, 0, 4 * P:5 * P] += 5.0
    with torch.no_grad():
        z, z2 = enc(x), enc(x2)
    assert not torch.allclose(z[:, 1, 4], z2[:, 1, 4])


def test_windows_in_a_batch_never_interact(x):
    enc = small()
    x2 = x.clone()
    x2[1] = torch.randn_like(x2[1])
    with torch.no_grad():
        z, z2 = enc(x), enc(x2)
    assert torch.allclose(z[0], z2[0], atol=1e-6) and torch.allclose(z[2], z2[2], atol=1e-6)


def test_observed_flags_are_used(x):
    enc = small()
    obs = torch.ones_like(x, dtype=torch.bool)
    obs[:, :, :P] = False
    with torch.no_grad():
        assert not torch.allclose(enc(x), enc(x, observed=obs))


def test_rope_depends_only_on_distance():
    rope = RotaryEmbedding(head_dim=8)
    q, k = torch.randn(8), torch.randn(8)

    def score(m, n):
        return (rope(q[None], torch.tensor([m])) * rope(k[None], torch.tensor([n]))).sum()

    assert torch.allclose(score(3, 1), score(103, 101), atol=1e-4)
    assert not torch.allclose(score(3, 1), score(3, 2))
    assert torch.allclose(rope(q[None], torch.tensor([7])).norm(), q.norm(), atol=1e-5)  # rotation


def test_attention_rejects_bad_sizes():
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=30, n_heads=4)


def test_bad_order_and_window_length():
    with pytest.raises(ValueError):
        small(order="diagonal")
    with pytest.raises(ValueError):
        small()(torch.randn(1, C, 100))


def test_gradients_reach_every_parameter(x):
    enc = small().train()
    enc(x).pow(2).mean().backward()
    missing = [n for n, p in enc.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing
