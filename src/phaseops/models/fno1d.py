"""One-dimensional Fourier Neural Operator models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch
from torch import nn

from phaseops.models.spectral_conv import SpectralConv1d

Tensor: TypeAlias = torch.Tensor
ActivationName = Literal["gelu", "relu", "tanh"]


@dataclass(frozen=True)
class FNO1DConfig:
    """
    Configuration for a 1D Fourier Neural Operator.

    Parameters
    ----------
    in_channels:
        Number of input channels. For example, ``3`` if the input is
        ``[u_k, x, epsilon]``.
    out_channels:
        Number of output channels. Usually ``1`` for scalar phase fields.
    modes:
        Number of Fourier modes used in each spectral convolution layer.
    width:
        Hidden channel width after lifting.
    n_layers:
        Number of Fourier layers.
    projection_hidden_channels:
        Hidden width of the final pointwise projection MLP.
    activation:
        Activation function used between Fourier layers.
    """

    in_channels: int
    out_channels: int = 1
    modes: int = 16
    width: int = 64
    n_layers: int = 4
    projection_hidden_channels: int = 128
    activation: ActivationName = "gelu"

    def __post_init__(self) -> None:
        if self.in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if self.out_channels <= 0:
            raise ValueError("out_channels must be positive.")
        if self.modes <= 0:
            raise ValueError("modes must be positive.")
        if self.width <= 0:
            raise ValueError("width must be positive.")
        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive.")
        if self.projection_hidden_channels <= 0:
            raise ValueError("projection_hidden_channels must be positive.")


def make_activation(name: ActivationName) -> nn.Module:
    """Construct an activation module from a name."""
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()

    raise ValueError(f"Unknown activation {name!r}.")


class FNO1D(nn.Module):
    """
    One-dimensional Fourier Neural Operator.

    Input shape
    -----------
    ``(batch, n_grid, in_channels)``

    Output shape
    ------------
    ``(batch, n_grid, out_channels)``

    Architecture
    ------------
    1. Pointwise lifting: ``in_channels -> width``.
    2. Several Fourier blocks:
       spectral convolution + pointwise convolution + activation.
    3. Pointwise projection: ``width -> projection_hidden_channels -> out_channels``.
    """

    def __init__(self, config: FNO1DConfig) -> None:
        super().__init__()

        self.config = config

        self.lift = nn.Linear(config.in_channels, config.width)

        self.spectral_layers = nn.ModuleList(
            [
                SpectralConv1d(
                    in_channels=config.width,
                    out_channels=config.width,
                    modes=config.modes,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.pointwise_layers = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=config.width,
                    out_channels=config.width,
                    kernel_size=1,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.activation = make_activation(config.activation)

        self.project = nn.Sequential(
            nn.Linear(config.width, config.projection_hidden_channels),
            make_activation(config.activation),
            nn.Linear(config.projection_hidden_channels, config.out_channels),
        )

    @property
    def in_channels(self) -> int:
        """Number of input channels."""
        return self.config.in_channels

    @property
    def out_channels(self) -> int:
        """Number of output channels."""
        return self.config.out_channels

    def forward(self, x: Tensor) -> Tensor:
        """
        Evaluate the FNO.

        Parameters
        ----------
        x:
            Tensor with shape ``(batch, n_grid, in_channels)``.

        Returns
        -------
        torch.Tensor
            Tensor with shape ``(batch, n_grid, out_channels)``.
        """
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, n_grid, in_channels).")
        if x.shape[-1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} input channels, got {x.shape[-1]}."
            )

        # Pointwise lifting:
        # (batch, n_grid, in_channels) -> (batch, n_grid, width)
        x = self.lift(x)

        # Fourier layers expect channels before spatial dimension:
        # (batch, n_grid, width) -> (batch, width, n_grid)
        x = x.permute(0, 2, 1)

        for layer_index, (spectral, pointwise) in enumerate(
            zip(self.spectral_layers, self.pointwise_layers, strict=True)
        ):
            x = spectral(x) + pointwise(x)

            # Common FNO pattern: use activation between Fourier layers.
            # We skip activation after the final Fourier block.
            if layer_index < self.config.n_layers - 1:
                x = self.activation(x)

        # Back to pointwise layout:
        # (batch, width, n_grid) -> (batch, n_grid, width)
        x = x.permute(0, 2, 1)

        # Pointwise projection:
        # (batch, n_grid, width) -> (batch, n_grid, out_channels)
        return self.project(x)
