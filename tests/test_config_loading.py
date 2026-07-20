"""Tests for low-level YAML mapping loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from phaseops.config import load_yaml_mapping


def test_load_yaml_mapping_returns_a_standard_dictionary(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("name: experiment\nvalue: 3\n", encoding="utf-8")

    assert load_yaml_mapping(path) == {"name": "experiment", "value": 3}
    assert type(load_yaml_mapping(path)) is dict


@pytest.mark.parametrize("text", ["- one\n- two\n", "null\n", "scalar\n"])
def test_load_yaml_mapping_rejects_non_mapping_roots(
    tmp_path: Path,
    text: str,
) -> None:
    path = tmp_path / "not-a-mapping.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=str(path)):
        load_yaml_mapping(path)
