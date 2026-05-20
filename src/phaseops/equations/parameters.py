"""Physical parameter dataclasses for phase-field equations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhaseFieldParams:
    """
    Physical parameters for Allen-Cahn and Cahn-Hilliard dynamics.

    Parameters
    ----------
    epsilon:
        Interface-width parameters. Smaller values create sharper
        interfaces and usually make the PDE harder to solve and learn.
    mobility:
        Positive mobility coefficient multiplying the PDE dynamics.
    """

    epsilon: float
    mobility: float = 1.0

    def __post_init__(self) -> None:
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if self.mobility <= 0:
            raise ValueError("mobility must be positive.")
