"""Smoke and package-boundary tests for the public Python surface."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from phaseops.analysis.support_ladder import (
    DISTANCE_COLUMN,
    MODEL_SEEDS,
    SHELLS,
    SUPPORT_LEVELS,
    TARGET_COLUMNS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_public_modules_import() -> None:
    for module_name in (
        "phaseops",
        "phaseops.analysis.support_ladder",
        "phaseops.metrics.one_step",
        "phaseops.data.model_inputs",
        "phaseops.training.checkpoints",
        "phaseops.studies",
        "phaseops.artifacts",
        "phaseops.paths",
    ):
        assert importlib.import_module(module_name) is not None


def test_support_ladder_schema_values_are_stable() -> None:
    assert SUPPORT_LEVELS == ("s0", "s1", "s2", "s3")
    assert SHELLS == ("a0", "a1", "a2", "a3", "a4")
    assert DISTANCE_COLUMN == "support_distance_knn_mean"
    assert MODEL_SEEDS == (5101, 5102, 5103)
    assert tuple(TARGET_COLUMNS) == (
        "final_error",
        "time_mean_error",
        "max_over_time_error",
    )


def test_package_source_contains_no_print_calls() -> None:
    package_root = REPO_ROOT / "src/phaseops"
    for path in package_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        print_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ]
        assert not print_calls, path


def test_studies_core_has_no_cli_or_terminal_rendering_imports() -> None:
    path = REPO_ROOT / "src/phaseops/studies.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }

    assert "argparse" not in imported
    assert "shlex" not in imported
