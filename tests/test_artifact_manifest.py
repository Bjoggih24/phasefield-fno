"""Integrity tests for the checksum-backed artifact inventory."""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

from phaseops.artifacts import MANIFEST_FIELDS, load_manifest, verify_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_manifest_schema_counts_and_identity_are_stable() -> None:
    rows = load_manifest()
    assert tuple(rows[0]) == MANIFEST_FIELDS
    assert Counter(row["artifact_type"] for row in rows) == {
        "dataset": 24,
        "checkpoint": 176,
        "rollout": 368,
    }
    assert len({row["artifact_id"] for row in rows}) == len(rows)
    assert len({row["path"] for row in rows}) == len(rows)
    assert {row["storage_backend"] for row in rows} == {"ordinary_git"}


def test_manifest_paths_and_completion_markers_exist() -> None:
    for row in load_manifest():
        assert (REPO_ROOT / row["path"]).exists(), row["path"]
        assert (REPO_ROOT / row["completion_marker"]).is_file(), row[
            "completion_marker"
        ]
        if row["artifact_type"] == "rollout":
            if row["role"] == "report_rendering_source":
                assert row["sha256"]
                assert row["path"].endswith(".npz")
            else:
                assert not row["sha256"]
                assert "completion_marker_sha256=" in row["notes"]


def test_default_verification_checks_inventory_and_sizes() -> None:
    errors, counts = verify_manifest()
    assert not errors
    assert counts == {"checkpoint": 176, "dataset": 24, "rollout": 368}


def test_artifact_cli_lists_manifest_without_numerical_imports() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/artifacts.py", "list", "--type", "dataset"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines()[-1] == "24 artifact(s)"
