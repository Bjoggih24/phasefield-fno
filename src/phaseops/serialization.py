"""JSON-safe serialization helpers for repository result tables."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def dataframe_records(
    table: pd.DataFrame,
    *,
    double_precision: int = 15,
) -> list[dict[str, Any]]:
    """Convert a DataFrame to ordered, JSON-safe record dictionaries."""
    value = json.loads(
        table.to_json(
            orient="records",
            double_precision=double_precision,
        )
    )
    if not isinstance(value, list):  # pragma: no cover - Pandas contract guard
        raise TypeError("Pandas record serialization did not return a list.")
    return value
