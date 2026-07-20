"""Internal command adapters for the support-ladder CLI."""

from __future__ import annotations

from typing import Any


def emit(*_args: Any, **_kwargs: Any) -> None:
    """Discard legacy terminal detail while preserving runner behavior."""
