"""Tests for explicit support-ladder CLI dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest

from phaseops.analysis.support_ladder import workflow
from scripts import analyze_support_ladder


@pytest.mark.parametrize(
    ("command", "handler_name", "arguments", "expected_kwargs"),
    [
        ("audit-supports", "audit_supports", [], {}),
        ("audit-shells", "audit_shells", [], {}),
        ("aggregate", "aggregate_rollouts", [], {}),
        (
            "reliability",
            "run_reliability_analysis",
            ["--n-splits", "3", "--seed", "7"],
            {
                "n_paired_bootstrap": 5000,
                "n_correlation_bootstrap": 2000,
                "n_splits": 3,
                "seed": 7,
            },
        ),
        (
            "breakpoints",
            "run_pooled_breakpoint_analysis",
            ["--min-segment-size", "12"],
            {"n_splits": 5, "min_segment_size": 12, "seed": 20260720},
        ),
        (
            "adjusted-breakpoints",
            "run_adjusted_breakpoint_analysis",
            ["--n-splits", "4"],
            {"n_splits": 4, "min_segment_size": 64, "seed": 20260721},
        ),
        (
            "bootstrap",
            "run_breakpoint_bootstrap",
            ["--n-bootstrap", "9", "--confidence-level", "0.8"],
            {
                "n_bootstrap": 9,
                "confidence_level": 0.8,
                "min_segment_size": 64,
                "max_breakpoint_candidates": 128,
                "seed": 20260722,
            },
        ),
        ("synthesize", "synthesize_support_geometry", [], {}),
    ],
)
def test_cli_dispatches_explicit_values_without_running_analysis(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
    handler_name: str,
    arguments: list[str],
    expected_kwargs: dict[str, object],
) -> None:
    calls: list[dict[str, object]] = []
    expected_path = tmp_path / f"{command}.json"

    def fake_handler(**kwargs: object) -> Path:
        calls.append(kwargs)
        return expected_path

    monkeypatch.setattr(workflow, handler_name, fake_handler)

    result = analyze_support_ladder.main([command, *arguments])

    assert result == expected_path
    assert calls == [expected_kwargs]


def test_cli_source_has_no_dynamic_import_or_argv_mutation() -> None:
    source = Path(analyze_support_ladder.__file__).read_text(encoding="utf-8")

    assert "importlib" not in source
    assert "sys.argv" not in source
