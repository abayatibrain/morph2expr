"""Encoder + contrastive loss tests."""

from __future__ import annotations

import math

import pytest
import torch

from morph2expr.models.contrastive import LearnableTemperature, symmetric_infonce
from morph2expr.models.encoders import (
    EncoderConfig,
    ExpressionEncoder,
    MorphologyEncoder,
    num_parameters,
)


def test_encoder_forward_shape() -> None:
    config = EncoderConfig(in_dim=64, hidden_dim=128, projection_dim=32)
    enc = MorphologyEncoder(config)
    x = torch.randn(8, 64)
    z = enc(x)
    assert z.shape == (8, 32)


def test_encoder_output_is_l2_normalized() -> None:
    enc = ExpressionEncoder(EncoderConfig(in_dim=16, hidden_dim=32, projection_dim=8))
    x = torch.randn(5, 16)
    z = enc(x)
    norms = torch.linalg.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones(5), atol=1e-6)


def test_param_count_in_expected_range() -> None:
    # ADR-0002 commits to "~1.5M params per encoder" as a rough budget;
    # actual count for in_dim=1024, hidden=512, proj=256, n_hidden=2 is
    # ~920k (524k + 262k + 131k Linear + a few k LayerNorm). The "~1.5M"
    # in the ADR was a loose target — actual is below it but well within
    # the medium-MLP range. Test gates a generous 0.5M-2M window so a
    # future ADR revision to grow the encoder (e.g. 3 hidden layers) is
    # also acceptable.
    enc = MorphologyEncoder(
        EncoderConfig(in_dim=1024, hidden_dim=512, projection_dim=256, n_hidden_layers=2)
    )
    n = num_parameters(enc)
    assert 500_000 < n < 2_000_000


def test_unknown_activation_raises() -> None:
    with pytest.raises(ValueError, match="unsupported activation"):
        MorphologyEncoder(EncoderConfig(in_dim=8, activation="swish"))


class TestLearnableTemperature:
    def test_initial_value(self) -> None:
        t = LearnableTemperature(init_value=0.07)
        assert float(t()) == pytest.approx(1.0 / 0.07, rel=1e-5)

    def test_log_temperature_param_exists(self) -> None:
        t = LearnableTemperature()
        names = [n for n, _ in t.named_parameters()]
        assert "log_temperature" in names

    def test_clamping(self) -> None:
        t = LearnableTemperature(init_value=0.07, max_log_temperature=math.log(10.0))
        # Force the parameter to a huge value and check the clamp kicks in.
        with torch.no_grad():
            t.log_temperature.fill_(100.0)
        assert float(t()) == pytest.approx(10.0, rel=1e-5)


class TestSymmetricInfoNCE:
    def test_perfect_alignment_gives_low_loss(self) -> None:
        # Two identical batches => the diagonal of (z @ z.T) is 1, off-
        # diagonal is < 1, so cross-entropy is small.
        z = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1)
        loss = symmetric_infonce(z, z, temperature=10.0)
        assert float(loss) < 1.0

    def test_random_batch_loss_around_log_batch(self) -> None:
        # For an uninformative random batch, the loss should sit around
        # log(batch_size) (the chance-level cross-entropy).
        torch.manual_seed(0)
        z_a = torch.nn.functional.normalize(torch.randn(32, 16), dim=-1)
        z_b = torch.nn.functional.normalize(torch.randn(32, 16), dim=-1)
        loss = float(symmetric_infonce(z_a, z_b, temperature=1.0))
        expected = math.log(32)
        assert abs(loss - expected) < 1.0

    def test_loss_is_symmetric(self) -> None:
        z_a = torch.nn.functional.normalize(torch.randn(8, 4), dim=-1)
        z_b = torch.nn.functional.normalize(torch.randn(8, 4), dim=-1)
        l1 = symmetric_infonce(z_a, z_b, temperature=2.0)
        l2 = symmetric_infonce(z_b, z_a, temperature=2.0)
        assert float(l1) == pytest.approx(float(l2), abs=1e-6)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            symmetric_infonce(torch.randn(4, 8), torch.randn(4, 16))
