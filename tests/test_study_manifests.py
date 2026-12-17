"""Integrity checks for declarative study manifests."""

from __future__ import annotations

import glob
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from phaseops.artifacts import load_manifest
from phaseops.studies import CommandSpec, output_status

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_ROOT = REPO_ROOT / "configs" / "studies"
REGISTRY_PATH = MANIFEST_ROOT / "registry.yaml"
ALLOWED_STATUSES = {"complete", "supporting", "development", "archived"}
FORBIDDEN_KEYS = {"phase", "stage", "tier"}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    assert isinstance(value, dict), f"{path} must contain a YAML mapping"
    return value


def _manifest_paths() -> list[Path]:
    return sorted(
        path for path in MANIFEST_ROOT.glob("*.yaml") if path.name != REGISTRY_PATH.name
    )


def _walk(value: Any) -> Iterator[tuple[str | None, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key), child
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield None, child
            yield from _walk(child)


def _comparisons(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    raw = manifest.get("comparisons", manifest.get("comparison", []))
    if isinstance(raw, dict):
        return [raw]
    assert isinstance(raw, list)
    return raw


def test_registry_lists_every_manifest_exactly_once() -> None:
    registry = _load_yaml(REGISTRY_PATH)
    entries = registry["manifests"]
    assert isinstance(entries, list)
    assert len(entries) == len(set(entries))
    assert set(entries) == {path.name for path in _manifest_paths()}


def test_schema_ids_statuses_and_forbidden_keys() -> None:
    study_ids: list[str] = []
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        assert manifest["schema_version"] == 1
        assert manifest["status"] in ALLOWED_STATUSES
        study_ids.append(manifest["study_id"])

        found = {key for key, _ in _walk(manifest) if key in FORBIDDEN_KEYS}
        assert not found, f"{path} uses forbidden keys: {sorted(found)}"

    assert len(study_ids) == len(set(study_ids))


def test_config_paths_and_globs_exist() -> None:
    for path in _manifest_paths():
        config_sets = _load_yaml(path).get("config_sets", {})
        assert isinstance(config_sets, dict)
        for values in config_sets.values():
            assert isinstance(values, list)
            for value in values:
                assert isinstance(value, str) and value.startswith("configs/")
                if glob.has_magic(value):
                    matches = glob.glob(str(REPO_ROOT / value), recursive=True)
                    assert matches, f"{path}: config glob has no matches: {value}"
                else:
                    assert (
                        REPO_ROOT / value
                    ).is_file(), f"{path}: missing config: {value}"


def test_declared_runners_cover_config_sets_and_exist() -> None:
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        config_sets = manifest.get("config_sets", {})
        runners = manifest.get("runners", {})
        assert set(config_sets) <= set(runners), f"{path}: missing runner metadata"
        for section, runner in runners.items():
            assert section in {"generation", "training", "evaluation"}
            assert isinstance(runner, str) and runner.endswith(".py")
            assert (REPO_ROOT / runner).is_file(), f"{path}: missing runner {runner}"


def test_declared_datasets_and_canonical_roots_exist() -> None:
    public = {
        r["path"]
        for r in load_manifest()
        if r["artifact_type"] == "dataset" and r["storage_backend"] != "private_backup"
    }
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        for key, value in _walk(manifest.get("data", {})):
            if key is None and isinstance(value, str) and value.endswith(".npz"):
                assert value in public, f"{path}: missing {value}"

        for key, value in _walk(manifest):
            if key in {"checkpoint_root", "rollout_root"}:
                assert isinstance(value, str)
                assert (REPO_ROOT / value).is_dir(), f"{path}: missing {value}"


def test_comparison_membership_and_outputs() -> None:
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        declared_methods = set(manifest.get("methods", {}))
        for comparison in _comparisons(manifest):
            methods = comparison["methods"]
            reference = comparison["reference_method"]
            assert set(methods) <= declared_methods
            assert reference in methods
            assert (REPO_ROOT / comparison["output_dir"]).is_dir()
            assert (REPO_ROOT / comparison["command"]).is_file()

        for output in manifest.get("canonical_outputs", []):
            assert (REPO_ROOT / output).exists(), f"{path}: missing {output}"


def test_analysis_commands_exist() -> None:
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        for item in manifest.get("analysis_workflow", []):
            command = item["command"]
            assert command[0] == "python"
            assert (REPO_ROOT / command[1]).is_file(), f"{path}: missing {command[1]}"


def test_active_manifests_have_no_legacy_path_groups() -> None:
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        groups = [value for key, value in _walk(manifest) if key == "legacy_path_group"]
        assert not groups, f"{path} retains legacy_path_group"


def test_study_data_covers_every_planned_run() -> None:
    for path in _manifest_paths():
        manifest = _load_yaml(path)
        for section in ("training", "evaluation"):
            datasets = set(manifest["data"][section])
            for pattern in manifest["config_sets"][section]:
                for config in REPO_ROOT.glob(pattern):
                    dataset = _load_yaml(config)["dataset_path"]
                    assert dataset in datasets, f"{path}: missing {section} {dataset}"


def test_planner_distinguishes_missing_and_archived(tmp_path):
    cmd = CommandSpec("training", "example", (), "model/best_model.pt")
    assert output_status(cmd, {}, tmp_path) == "pending"
    target = tmp_path / cmd.expected_output
    target.parent.mkdir()
    assert output_status(cmd, {}, tmp_path) == "incomplete"
    row = {
        "storage_backend": "ordinary_git",
        "path": cmd.expected_output,
        "size_bytes": "3",
        "resolved_config": "",
    }
    index = {cmd.expected_output: row}
    assert output_status(cmd, index, tmp_path) == "missing"
    row["storage_backend"] = "scientific_archive"
    assert output_status(cmd, index, tmp_path) == "archived"
    target.write_bytes(b"x")
    assert output_status(cmd, index, tmp_path) == "incomplete"
    target.write_bytes(b"abc")
    assert output_status(cmd, index, tmp_path) == "complete"
