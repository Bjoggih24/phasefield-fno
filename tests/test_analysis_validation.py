"""Characterization tests for tabular analysis validation."""

from __future__ import annotations

import pandas as pd
import pytest

from phaseops.analysis._validation import require_columns, require_unique_keys


def test_required_columns_sort_missing_names_and_preserve_table_name() -> None:
    table = pd.DataFrame({"present": [1]})

    with pytest.raises(
        ValueError,
        match=r"^rollouts is missing columns: first, second$",
    ):
        require_columns(
            table,
            ("second", "present", "first"),
            table_name="rollouts",
        )


def test_required_columns_sort_missing_names_from_a_set() -> None:
    table = pd.DataFrame({"present": [1]})

    with pytest.raises(
        ValueError,
        match=r"^rollouts is missing columns: alpha, middle, zeta$",
    ):
        require_columns(
            table,
            {"zeta", "present", "alpha", "middle"},
            table_name="rollouts",
        )


def test_required_columns_reject_empty_table() -> None:
    with pytest.raises(ValueError, match=r"^rollouts must be non-empty\.$"):
        require_columns(
            pd.DataFrame(columns=["value"]),
            ("value",),
            table_name="rollouts",
        )


def test_duplicate_key_diagnostic_names_table_and_key_columns() -> None:
    table = pd.DataFrame({"support": ["s0", "s0"], "seed": [1, 1]})

    with pytest.raises(ValueError) as exc_info:
        require_unique_keys(
            table,
            ("support", "seed"),
            table_name="rollouts",
        )

    message = str(exc_info.value)
    assert message.startswith("rollouts contains duplicate keys for columns:")
    assert "support" in message
    assert "seed" in message


def test_empty_tables_can_be_allowed_explicitly() -> None:
    require_columns(
        pd.DataFrame(columns=["value"]),
        ("value",),
        table_name="optional",
        allow_empty=True,
    )


def test_duplicate_validation_checks_key_columns() -> None:
    table = pd.DataFrame(
        {
            "support_level": ["s0", "s0"],
            "target": ["final_error", "final_error"],
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"^bootstrap contains duplicate keys for columns: "
            r"support_level, target\.$"
        ),
    ):
        require_unique_keys(
            table,
            ("support_level", "target"),
            table_name="bootstrap",
        )
