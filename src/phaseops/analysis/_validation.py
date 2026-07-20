"""Private validation helpers shared by tabular analyses."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence

import pandas as pd


def require_columns(
    table: pd.DataFrame,
    columns: Collection[str],
    *,
    table_name: str = "table",
    allow_empty: bool = False,
    missing_phrase: str = "columns",
) -> None:
    """Require named columns and, by default, at least one table row."""
    if table.empty and not allow_empty:
        raise ValueError(f"{table_name} must be non-empty.")

    missing = sorted(column for column in columns if column not in table.columns)
    if missing:
        raise ValueError(
            f"{table_name} is missing {missing_phrase}: " + ", ".join(missing)
        )


def require_unique_keys(
    table: pd.DataFrame,
    keys: Sequence[str],
    *,
    table_name: str = "table",
    duplicate_message: Callable[[pd.DataFrame], str] | None = None,
    missing_phrase: str = "columns",
) -> None:
    """Require each combination of key-column values to occur once."""
    key_columns = tuple(keys)
    require_columns(
        table,
        key_columns,
        table_name=table_name,
        allow_empty=True,
        missing_phrase=missing_phrase,
    )
    duplicated = table.duplicated(list(key_columns), keep=False)
    if duplicated.any():
        duplicate_rows = table.loc[duplicated, list(key_columns)]
        if duplicate_message is not None:
            raise ValueError(duplicate_message(duplicate_rows))
        names = ", ".join(key_columns)
        raise ValueError(f"{table_name} contains duplicate keys for columns: {names}.")
