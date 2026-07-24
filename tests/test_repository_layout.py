"""Repository-level invariants for the artifact/results migration."""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from phaseops.artifacts import load_manifest, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "aa7cd501d20c2172d8f227b1a0bea2ecc5cc220d"
OLD_RESULTS_ROOTS = ("data", "models", "evaluations", "analysis")
STALE_CONFIG_PARTS = (
    "results/data",
    "results/models",
    "results/evaluations/rollouts",
    "training_data_audit",
    "/data_support/",
    "/tier_a/",
    "/tier_b/",
    "/formal_ladder/",
)
REPORT_INCLUDE_PATHS = (
    "sections/01-introduction.qmd",
    "sections/02-phase-field-and-time-stepping.qmd",
    "sections/03-stable-but-wrong.qmd",
    "sections/04-support-interventions.qmd",
    "sections/05-support-breadth-and-reliability.qmd",
    "sections/06-cahn-hilliard-structure.qmd",
    "sections/07-discussion-and-limitations.qmd",
    "sections/08-conclusion.qmd",
    "appendices/A-numerical-and-implementation-details.qmd",
    "appendices/B-baselines-checkpoints-and-seeds.qmd",
    "appendices/C-allen-cahn-interventions.qmd",
    "appendices/D-support-coordinate-development.qmd",
    "appendices/E-formal-ladder-sensitivities.qmd",
    "appendices/F-cahn-hilliard-sweep.qmd",
    "appendices/G-additional-stable-wrong-example.qmd",
    "appendices/H-reproducibility-and-provenance.qmd",
)
FROZEN_REPORT_SOURCE_PATHS = (
    "report/_quarto.yml",
    "report/appendices/A-numerical-and-implementation-details.qmd",
    "report/appendices/B-baselines-checkpoints-and-seeds.qmd",
    "report/appendices/C-allen-cahn-interventions.qmd",
    "report/appendices/D-support-coordinate-development.qmd",
    "report/appendices/E-formal-ladder-sensitivities.qmd",
    "report/appendices/F-cahn-hilliard-sweep.qmd",
    "report/appendices/G-additional-stable-wrong-example.qmd",
    "report/appendices/H-reproducibility-and-provenance.qmd",
    "report/references.bib",
    "report/report.qmd",
    "report/sections/01-introduction.qmd",
    "report/sections/02-phase-field-and-time-stepping.qmd",
    "report/sections/03-stable-but-wrong.qmd",
    "report/sections/04-support-interventions.qmd",
    "report/sections/05-support-breadth-and-reliability.qmd",
    "report/sections/06-cahn-hilliard-structure.qmd",
    "report/sections/07-discussion-and-limitations.qmd",
    "report/sections/08-conclusion.qmd",
    "report/styles.css",
)
FROZEN_REPORT_SOURCE_SHA256 = (
    "5be2321f2baa494b30adce04d44593ff602e38c5e703aff247ba6c9c184ff632"
)


def _tracked(suffix: str) -> list[Path]:
    output = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            f"*{suffix}",
        ],
        cwd=REPO_ROOT,
        text=True,
    )
    return [REPO_ROOT / value for value in output.splitlines()]


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _combined_report_source_sha256(paths: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for relative in paths:
        encoded_path = relative.encode("utf-8")
        data = (REPO_ROOT / relative).read_bytes()
        digest.update(len(encoded_path).to_bytes(8, byteorder="big"))
        digest.update(encoded_path)
        digest.update(len(data).to_bytes(8, byteorder="big"))
        digest.update(data)
    return digest.hexdigest()


def test_old_result_roots_are_absent_and_results_have_no_binaries() -> None:
    for name in OLD_RESULTS_ROOTS:
        assert not (REPO_ROOT / "results" / name).exists()
    assert not list((REPO_ROOT / "results").rglob("*.npz"))
    assert not list((REPO_ROOT / "results").rglob("*.pt"))


def test_all_tracked_binaries_are_in_the_artifact_tree() -> None:
    datasets = _tracked(".npz")
    checkpoints = _tracked(".pt")
    assert len(datasets) == 26
    assert len(checkpoints) == 176
    canonical_datasets = [
        path
        for path in datasets
        if path.is_relative_to(REPO_ROOT / "artifacts" / "datasets")
    ]
    report_exports = [
        path
        for path in datasets
        if path.is_relative_to(REPO_ROOT / "artifacts" / "rollouts" / "report_exports")
    ]
    assert len(canonical_datasets) == 24
    assert len(report_exports) == 2
    assert all(
        path.is_relative_to(REPO_ROOT / "artifacts" / "checkpoints")
        for path in checkpoints
    )
    assert sum(path.name == "best_model.pt" for path in checkpoints) == 88
    assert sum(path.name == "last_model.pt" for path in checkpoints) == 88


def test_run_config_inputs_and_outputs_resolve() -> None:
    checked = 0
    for path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        if "configs/studies" in path.as_posix():
            continue
        config = _load_yaml(path)
        for key in ("dataset_path", "checkpoint_path", "output_path", "output_dir"):
            value = config.get(key)
            if not isinstance(value, str):
                continue
            checked += 1
            assert (REPO_ROOT / value).exists(), f"{path}: missing {key}={value}"
    assert checked


def test_study_config_globs_and_canonical_outputs_resolve() -> None:
    for path in sorted((REPO_ROOT / "configs" / "studies").glob("*.yaml")):
        if path.name == "registry.yaml":
            continue
        manifest = _load_yaml(path)
        for patterns in manifest.get("config_sets", {}).values():
            for pattern in patterns:
                matches = glob.glob(str(REPO_ROOT / pattern), recursive=True)
                assert matches, f"{path}: unmatched config path or glob: {pattern}"
        for output in manifest.get("canonical_outputs", []):
            assert (REPO_ROOT / output).exists(), f"{path}: missing {output}"


def test_active_configs_contain_no_obsolete_paths() -> None:
    failures = []
    for path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        for stale in STALE_CONFIG_PARTS:
            if stale in text:
                failures.append(f"{path.relative_to(REPO_ROOT)}: {stale}")
    assert not failures, "Obsolete config paths:\n" + "\n".join(failures)


def test_migration_manifest_is_collision_free_and_byte_exact() -> None:
    path = REPO_ROOT / "docs" / "path_migration.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2089
    assert len({row["old_path"] for row in rows}) == len(rows)
    assert len({row["new_path"] for row in rows}) == len(rows)
    for row in rows:
        assert (REPO_ROOT / row["new_path"]).is_file()
        subprocess.run(
            ["git", "cat-file", "-e", f"{BASE_COMMIT}:{row['old_path']}"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        )
        if (
            Path(row["new_path"]).suffix.lower()
            in {
                ".pt",
                ".npz",
                ".csv",
                ".json",
                ".png",
            }
            and row["category"] != "active_config"
        ):
            assert row["byte_identical"] == "true"
            assert row["sha256_before"] == row["sha256_after"]


def test_every_binary_matches_its_manifest_checksum() -> None:
    rows = {
        row["path"]: row
        for row in load_manifest()
        if row["artifact_type"] in {"dataset", "checkpoint"}
    }
    assert len(rows) == 200
    for relative, row in rows.items():
        assert sha256_file(REPO_ROOT / relative) == row["sha256"]


def test_completed_study_plans_remain_complete() -> None:
    for study in ("reported_baselines", "support_ladder"):
        result = subprocess.run(
            [sys.executable, "scripts/study.py", "plan", study, "--format", "json"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        plan = json.loads(result.stdout)
        assert plan and all(item["complete"] for item in plan)


def test_report_sources_match_frozen_technical_correction() -> None:
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "report"],
        cwd=REPO_ROOT,
        text=True,
    )
    versionable = output.splitlines()
    observed_sources = sorted(
        value
        for value in versionable
        if value
        in {
            "report/_quarto.yml",
            "report/references.bib",
            "report/report.qmd",
            "report/styles.css",
        }
        or (
            value.endswith(".qmd")
            and value.startswith(("report/sections/", "report/appendices/"))
        )
    )
    assert observed_sources == list(FROZEN_REPORT_SOURCE_PATHS), (
        "Frozen report source set changed:\n"
        f"expected={FROZEN_REPORT_SOURCE_PATHS!r}\n"
        f"observed={tuple(observed_sources)!r}"
    )

    assembly = (REPO_ROOT / "report" / "report.qmd").read_text(encoding="utf-8")
    included = tuple(re.findall(r"\{\{< include ([^ >]+) >\}\}", assembly))
    assert included == REPORT_INCLUDE_PATHS
    for relative in included:
        target = REPO_ROOT / "report" / relative
        assert target.is_file()
        assert f"report/{relative}" in observed_sources

    observed_digest = _combined_report_source_sha256(FROZEN_REPORT_SOURCE_PATHS)
    assert observed_digest == FROZEN_REPORT_SOURCE_SHA256, (
        "Frozen technical-correction report sources changed:\n"
        f"paths={FROZEN_REPORT_SOURCE_PATHS!r}\n"
        f"expected_sha256={FROZEN_REPORT_SOURCE_SHA256}\n"
        f"observed_sha256={observed_digest}"
    )
