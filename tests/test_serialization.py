"""Characterization tests for DataFrame record serialization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phaseops.serialization import dataframe_records


def test_dataframe_records_are_json_safe_and_deterministic() -> None:
    table = pd.DataFrame(
        {
            "integer": np.asarray([1, 2], dtype=np.int64),
            "floating": np.asarray([1.25, np.nan], dtype=np.float64),
            "boolean": np.asarray([True, False], dtype=np.bool_),
            "string": ["alpha", "beta"],
        }
    )
    expected = [
        {
            "integer": 1,
            "floating": 1.25,
            "boolean": True,
            "string": "alpha",
        },
        {
            "integer": 2,
            "floating": None,
            "boolean": False,
            "string": "beta",
        },
    ]

    assert dataframe_records(table) == expected
    assert dataframe_records(table) == dataframe_records(table)
