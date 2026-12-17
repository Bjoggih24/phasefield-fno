"""Repository-level invariants for the artifact/results migration."""

from __future__ import annotations

import csv
import glob
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from phaseops.artifacts import load_manifest, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = {
    row["path"]: row["sha256"]
    for row in load_manifest()
    if row["storage_backend"] != "ordinary_git"
}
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
REPORT_SOURCE_PATHS = {
    "report/_quarto.yml",
    "report/references.bib",
    "report/report.qmd",
    "report/styles.css",
    "report/pdf-figures.lua",
    *(f"report/{path}" for path in REPORT_INCLUDE_PATHS),
}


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


def test_old_result_roots_are_absent_and_results_have_no_binaries() -> None:
    for name in OLD_RESULTS_ROOTS:
        assert not (REPO_ROOT / "results" / name).exists()
    assert not list((REPO_ROOT / "results").rglob("*.npz"))
    assert not list((REPO_ROOT / "results").rglob("*.pt"))


def test_all_tracked_binaries_are_in_the_artifact_tree() -> None:
    datasets = _tracked(".npz")
    checkpoints = _tracked(".pt")
    rows = load_manifest()
    binaries = [r for r in rows if r["path"].endswith((".npz", ".pt"))]
    assert len(binaries) == 202
    tracked = {
        REPO_ROOT / r["path"]
        for r in binaries
        if r["storage_backend"] == "ordinary_git"
    }
    assert set(datasets + checkpoints) == tracked
    assert len(datasets) == 3 and len(checkpoints) == 1
    assert sum("report_exports" in path.parts for path in datasets) == 2
    assert sum(r["path"].endswith("best_model.pt") for r in binaries) == 88
    assert sum(r["path"].endswith("last_model.pt") for r in binaries) == 88
    excluded = [r["path"] for r in binaries if r["storage_backend"] != "ordinary_git"]
    ignored = subprocess.check_output(
        ["git", "check-ignore", "--no-index", "--stdin"],
        input="\n".join(excluded) + "\n",
        cwd=REPO_ROOT,
        text=True,
    )
    assert set(ignored.splitlines()) == set(excluded)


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
            assert (
                REPO_ROOT / value
            ).exists() or value in EXTERNAL, f"{path}: missing {key}={value}"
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
    path = Path(__file__).with_name("fixtures") / "migration.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2089
    for key in ("source_key", "destination"):
        assert len({row[key] for row in rows}) == len(rows)
    for row in rows:
        relative = row["destination"]
        target = REPO_ROOT / relative
        actual = sha256_file(target) if target.is_file() else EXTERNAL.get(relative)
        assert actual == row["sha256"], relative


def test_every_binary_matches_its_manifest_checksum() -> None:
    rows = {
        row["path"]: row
        for row in load_manifest()
        if row["artifact_type"] in {"dataset", "checkpoint"}
    }
    assert len(rows) == 200
    checksums = {
        line[66:]: line[:64]
        for line in (REPO_ROOT / "artifacts/checksums.sha256").read_text().splitlines()
    }
    for relative, row in rows.items():
        assert checksums[relative] == row["sha256"]
        if relative not in EXTERNAL or (REPO_ROOT / relative).exists():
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
        assert plan
        for item in plan:
            marker = item["expected_output"]
            local = (REPO_ROOT / marker).is_file()
            assert local or marker in EXTERNAL
            assert item["complete"] == local
            assert item["status"] == ("complete" if local else "archived")


def test_report_sources_and_assembly() -> None:
    """Keep the assembly complete while allowing reviewed text revisions."""
    report = REPO_ROOT / "report"
    sources = set(
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "report"],
            cwd=REPO_ROOT,
            text=True,
        ).splitlines()
    )
    assert REPORT_SOURCE_PATHS <= sources
    assert {path for path in sources if path.endswith(".qmd")} == {
        path for path in REPORT_SOURCE_PATHS if path.endswith(".qmd")
    }
    for source in REPORT_SOURCE_PATHS:
        assert (REPO_ROOT / source).read_text(encoding="utf-8").strip(), source

    assembly = (report / "report.qmd").read_text(encoding="utf-8")
    included = tuple(re.findall(r"\{\{< include ([^ >]+) >\}\}", assembly))
    assert included == REPORT_INCLUDE_PATHS
    metadata = yaml.safe_load(assembly.split("---", 2)[1])
    assert metadata["bibliography"] == "references.bib"
    formats = _load_yaml(report / "_quarto.yml")["format"]
    assert {"html", "pdf"} <= formats.keys()
    assert formats["html"]["css"] == "styles.css"

    chapters = [(report / path).read_text(encoding="utf-8") for path in included]
    for path, chapter in zip(included, chapters, strict=True):
        assert len(re.findall(r"^# .+", chapter, re.MULTILINE)) == 1, path
        if path.startswith("appendices/"):
            letter = Path(path).name[0]
            assert re.search(
                rf"^# Appendix {letter}\b.*\.unnumbered", chapter, re.MULTILINE
            )


def test_report_references_resolve() -> None:
    """Check local assets, citation keys and Quarto targets before rendering."""
    report = REPO_ROOT / "report"
    text = "\n".join(
        (report / name).read_text(encoding="utf-8")
        for name in ("report.qmd", *REPORT_INCLUDE_PATHS)
    )
    bibliography = (report / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"^@\w+\{([^,]+),", bibliography, re.MULTILINE)
    assert len(keys) == len(set(keys))
    targets = re.findall(r"#((?:fig|eq|tbl|sec)-[\w-]+)(?=[ }])", text)
    assert len(targets) == len(set(targets))
    references = set(re.findall(r"(?<!\w)@([\w-]+)", text))
    assert references <= set(keys) | set(targets)
    # Quarto cannot number a cross-reference to an unnumbered appendix.
    unnumbered = re.findall(r"^# .*?\.unnumbered.*?#(sec-[\w-]+)", text, re.MULTILINE)
    assert references.isdisjoint(unnumbered)
    assert set(re.findall(r"\]\(#([\w-]+)\)", text)) <= set(targets)
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert images
    for path in images:
        assert (report / path).is_file(), path
