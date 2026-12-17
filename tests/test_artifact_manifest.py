"""Integrity tests for the checksum-backed artifact inventory."""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from phaseops.artifacts import (
    MANIFEST_FIELDS,
    load_manifest,
    restore_archive,
    sha256_file,
    verify_manifest,
    write_checksums,
    write_manifest,
)
from phaseops.paths import ProjectPaths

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
    assert Counter(row["storage_backend"] for row in rows) == {
        "ordinary_git": 370,
        "scientific_archive": 170,
        "private_backup": 28,
    }


def test_manifest_paths_and_completion_markers_exist() -> None:
    for row in load_manifest():
        if (
            row["storage_backend"] != "ordinary_git"
            and not (REPO_ROOT / row["path"]).exists()
        ):
            assert row["completion_marker"] == row["path"]
            assert row["sha256"]
            continue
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
    errors, counts = verify_manifest(scope="git", hash_contents=True)
    assert not errors
    assert counts == Counter(
        r["artifact_type"] for r in load_manifest() if (REPO_ROOT / r["path"]).exists()
    )
    missing = [
        r
        for r in load_manifest()
        if r["storage_backend"] == "scientific_archive"
        and not (REPO_ROOT / r["path"]).exists()
    ]
    assert len(verify_manifest()[0]) == len(missing)


def test_artifact_cli_lists_manifest_without_numerical_imports() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/artifacts.py", "list", "--type", "dataset"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines()[-1] == "24 artifact(s)"


def test_archive_verification_and_safe_restore(tmp_path: Path) -> None:
    paths = ProjectPaths.from_repo_root(tmp_path / "checkout")
    paths.artifacts_root.mkdir(parents=True)
    archive = tmp_path / "archive"
    row = next(
        r for r in load_manifest() if r["storage_backend"] == "scientific_archive"
    )
    payload = archive / row["path"]
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"abc")
    row.update(size_bytes="3", sha256=sha256_file(payload))
    write_manifest([row], paths.artifacts_root / "manifest.csv")
    write_checksums(paths)
    assert not verify_manifest(paths=paths, scope="git", hash_contents=True)[0]
    assert "missing required" in verify_manifest(paths=paths)[0][0]
    write_manifest([{**row, "size_bytes": "4"}], archive / "inventory.csv")
    with pytest.raises(ValueError, match="inventory differs"):
        restore_archive(archive, paths=paths)
    write_manifest([row], archive / "inventory.csv")
    payload.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt archive"):
        restore_archive(archive, paths=paths)
    destination = paths.repo_root / row["path"]
    assert not destination.exists()
    payload.write_bytes(b"abc")
    assert restore_archive(archive, paths=paths) == 1
    assert restore_archive(archive, paths=paths) == 0
    assert not verify_manifest(paths=paths, hash_contents=True)[0]
    destination.write_bytes(b"bad")
    assert verify_manifest(paths=paths, scope="git", hash_contents=True)[0]
    with pytest.raises(ValueError, match="refusing overwrite"):
        restore_archive(archive, paths=paths)
    assert destination.read_bytes() == b"bad"

    destination.unlink()
    row["storage_backend"] = "ordinary_git"
    write_manifest([row], paths.artifacts_root / "manifest.csv")
    assert "missing artifact" in verify_manifest(paths=paths, scope="git")[0][0]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("storage_backend", "unknown"),
        ("path", "../x"),
        ("sha256", "1234"),
        ("size_bytes", "-1"),
        ("completion_marker", "/tmp/x"),
    ],
)
def test_invalid_inventory(tmp_path, key, value):
    target = tmp_path / "inventory.csv"
    row = load_manifest()[0]
    write_manifest([{**row, key: value}], target)
    with pytest.raises(ValueError):
        load_manifest(target)
    write_manifest([row, row], target)
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(target)
