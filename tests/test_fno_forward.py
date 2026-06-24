"""Tests for 1D FNO model forward passes."""

from __future__ import annotations

import torch

from phaseops.models.fno1d import FNO1D, FNO1DConfig
from phaseops.models.spectral_conv import SpectralConv1d


def test_spectral_conv1d_forward_shape() -> None:
    batch_size = 4
    in_channels = 3
    out_channels = 8
    n_grid = 64
    modes = 12

    layer = SpectralConv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        modes=modes,
    )

    x = torch.randn(batch_size, in_channels, n_grid)
    y = layer(x)

    assert y.shape == (batch_size, out_channels, n_grid)
    assert torch.isfinite(y).all()


def test_fno1d_forward_shape() -> None:
    batch_size = 4
    n_grid = 128
    in_channels = 3
    out_channels = 1

    config = FNO1DConfig(
        in_channels=in_channels,
        out_channels=out_channels,
        modes=16,
        width=32,
        n_layers=4,
        projection_hidden_channels=64,
    )

    model = FNO1D(config)

    x = torch.randn(batch_size, n_grid, in_channels)
    y = model(x)

    assert y.shape == (batch_size, n_grid, out_channels)
    assert torch.isfinite(y).all()


def test_fno1d_accepts_dataset_batch_shape() -> None:
    batch_size = 2
    n_grid = 128

    # Channels are [u_k, x, epsilon].
    inputs = torch.randn(batch_size, n_grid, 3)

    config = FNO1DConfig(
        in_channels=3,
        out_channels=1,
        modes=16,
        width=32,
        n_layers=4,
        projection_hidden_channels=64,
    )

    model = FNO1D(config)
    outputs = model(inputs)

    assert outputs.shape == (batch_size, n_grid, 1)


def test_fno1d_backward_pass() -> None:
    batch_size = 2
    n_grid = 64

    config = FNO1DConfig(
        in_channels=3,
        out_channels=1,
        modes=12,
        width=16,
        n_layers=3,
        projection_hidden_channels=32,
    )

    model = FNO1D(config)

    inputs = torch.randn(batch_size, n_grid, 3)
    targets = torch.randn(batch_size, n_grid, 1)

    outputs = model(inputs)
    loss = torch.mean((outputs - targets) ** 2)

    loss.backward()

    gradients_exist = [
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert all(gradients_exist)


def test_fno1d_raises_on_wrong_channel_count() -> None:
    config = FNO1DConfig(
        in_channels=3,
        out_channels=1,
        modes=8,
        width=16,
        n_layers=2,
    )

    model = FNO1D(config)

    x = torch.randn(2, 64, 4)

    try:
        model(x)
    except ValueError as exc:
        assert "Expected 3 input channels" in str(exc)
    else:
        raise AssertionError("Expected ValueError for wrong channel count.")


def test_spectral_conv1d_double_forward_shape() -> None:
    layer = SpectralConv1d(in_channels=3, out_channels=5, modes=12).double()

    x = torch.randn(2, 3, 64, dtype=torch.float64)
    y = layer(x)

    assert y.shape == (2, 5, 64)
    assert y.dtype == torch.float64
    assert torch.isfinite(y).all()
