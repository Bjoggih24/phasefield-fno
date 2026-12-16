"""Tests for deterministic, side-effect-free project paths."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from phaseops.config import load_yaml_mapping
from phaseops.paths import DEFAULT_PATHS, ProjectPaths
from scripts.analyze_rollout_failure_modes import infer_dataset_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_paths_resolve_from_the_source_tree() -> None:
    assert DEFAULT_PATHS == ProjectPaths.from_repo_root(REPO_ROOT)
    assert DEFAULT_PATHS.configs_root == REPO_ROOT / "configs"
    assert DEFAULT_PATHS.artifacts_root == REPO_ROOT / "artifacts"
    assert DEFAULT_PATHS.results_root == REPO_ROOT / "results"
    assert DEFAULT_PATHS.report_root == REPO_ROOT / "report"


def test_failure_analysis_resolves_reported_datasets(tmp_path: Path) -> None:
    configs = sorted(DEFAULT_PATHS.configs_root.glob("evaluation/*/reported/*.yaml"))
    assert configs
    for config in configs:
        run = load_yaml_mapping(config)
        relative = Path(run["dataset_path"]).relative_to("artifacts/datasets")
        inferred = infer_dataset_path(Path(run["output_dir"]), tmp_path)
        assert inferred == tmp_path / relative


def test_project_paths_are_immutable_and_do_not_create_directories(
    tmp_path: Path,
) -> None:
    missing_root = tmp_path / "not-created"
    paths = ProjectPaths.from_repo_root(missing_root)
    assert not missing_root.exists()
    with pytest.raises(FrozenInstanceError):
        paths.repo_root = tmp_path  # type: ignore[misc]


def test_import_is_cwd_independent_and_lightweight(tmp_path: Path) -> None:
    code = (
        "import sys; from phaseops.paths import DEFAULT_PATHS; "
        "assert 'torch' not in sys.modules; assert 'pandas' not in sys.modules; "
        "print(DEFAULT_PATHS.repo_root)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
    assert Path(result.stdout.strip()) == REPO_ROOT
