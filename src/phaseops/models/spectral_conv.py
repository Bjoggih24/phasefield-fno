"""Spectral convolution layers for Fourier Neural Operators."""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import nn

Tensor: TypeAlias = torch.Tensor


class SpectralConv1d(nn.Module):
    """
    One-dimensional spectral convolution layer.

    This layer takes an input tensor with shape

        (batch, in_channels, n_grid)

    applies a real FFT along the spatial dimension, multiplies the first
    ``modes`` Fourier coefficients by learned complex weights, and transforms
    back to physical space.

    Parameters
    ----------
    in_channels:
        Number of input channels.
    out_channels:
        Number of output channels.
    modes:
        Number of low Fourier modes to learn.

    Notes
    -----
    The layer only parameterizes low-frequency Fourier modes directly. Higher
    modes are set to zero inside this linear spectral operator. In a full FNO,
    nonlinear activations and pointwise channel mixing can still create richer
    spatial structure across layers.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if out_channels <= 0:
            raise ValueError("out_channels must be positive.")
        if modes <= 0:
            raise ValueError("modes must be positive.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        # Small initialization scale, following the spirit of common FNO
        # implementations. These are complex-valued learned Fourier weights.
        scale = 1.0 / (in_channels * out_channels)

        weight_real = scale * torch.randn(in_channels, out_channels, modes)
        weight_imag = scale * torch.randn(in_channels, out_channels, modes)

        self.weight = nn.Parameter(torch.complex(weight_real, weight_imag))

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply spectral convolution.

        Parameters
        ----------
        x:
            Tensor with shape ``(batch, in_channels, n_grid)``.

        Returns
        -------
        torch.Tensor
            Tensor with shape ``(batch, out_channels, n_grid)``.
        """
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, in_channels, n_grid).")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )

        batch_size = x.shape[0]
        n_grid = x.shape[-1]

        # rfft shape: (batch, in_channels, n_grid // 2 + 1)
        x_ft = torch.fft.rfft(x, dim=-1)

        n_freq = x_ft.shape[-1]
        n_modes = min(self.modes, n_freq)

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            n_freq,
            device=x.device,
            dtype=torch.cfloat,
        )

        # Multiply selected Fourier modes:
        #
        # x_ft[:, :, :n_modes]       has shape (batch, in_channels, modes)
        # self.weight[:, :, :modes]  has shape (in_channels, out_channels, modes)
        #
        # result has shape (batch, out_channels, modes)
        out_ft[:, :, :n_modes] = torch.einsum(
            "bim,iom->bom",
            x_ft[:, :, :n_modes],
            self.weight[:, :, :n_modes],
        )

        # Back to physical space.
        out = torch.fft.irfft(out_ft, n=n_grid, dim=-1)

        return out
