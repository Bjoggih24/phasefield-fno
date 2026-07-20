"""Regression tests for the reduced, manifest-aware script surface."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from scripts.analyze_support_ladder import COMMAND_MODULES

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
MANIFEST_ROOT = REPO_ROOT / "configs" / "studies"
RETIRED_PYTHON_NAMES = {
    "generate_allen_cahn_data.py",
    "generate_cahn_hilliard_data.py",
    "audit_ac_formal_support_levels.py",
    "audit_ac_formal_shells.py",
    "analyze_ac_formal_ladder_rollouts.py",
    "analyze_ac_formal_ladder_inference.py",
    "analyze_ac_formal_ladder_breakpoints.py",
    "analyze_ac_formal_ladder_adjusted_breakpoints.py",
    "analyze_ac_formal_ladder_adjusted_breakpoint_bootstrap.py",
    "summarize_ac_formal_ladder_support_geometry.py",
    "print_ch_mass_penalty_rollouts.py",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _manifests() -> list[dict[str, Any]]:
    return [
        _load_yaml(path)
        for path in sorted(MANIFEST_ROOT.glob("*.yaml"))
        if path.name != "registry.yaml"
    ]


def _python_files_in_repository_state() -> set[str]:
    result = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "scripts/*.py",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {line for line in result.stdout.splitlines() if line}


def test_no_tracked_shell_scripts_remain() -> None:
    result = subprocess.run(
        ["git", "ls-files", "scripts/*.sh"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == ""


def test_manifest_script_references_exist_and_are_python_files() -> None:
    available = _python_files_in_repository_state()
    for manifest in _manifests():
        referenced = set(manifest.get("runners", {}).values())
        comparisons = manifest.get("comparisons", manifest.get("comparison", []))
        if isinstance(comparisons, dict):
            comparisons = [comparisons]
        referenced.update(item["command"] for item in comparisons)
        referenced.update(
            item["command"][1] for item in manifest.get("analysis_workflow", [])
        )
        for script in referenced:
            assert script in available
            assert (REPO_ROOT / script).is_file()


def test_retired_python_names_are_absent_from_active_docs_and_manifests() -> None:
    active_paths = [REPO_ROOT / "README.md", REPO_ROOT / "results" / "README.md"]
    active_paths.extend((REPO_ROOT / "configs").rglob("*.md"))
    active_paths.extend(MANIFEST_ROOT.glob("*.yaml"))
    active_paths.extend(
        path
        for path in (REPO_ROOT / "docs").glob("*.md")
        if path.name != "script_retirement.md"
    )
    active_paths.append(SCRIPTS_ROOT / "README.md")
    text = "\n".join(path.read_text(encoding="utf-8") for path in active_paths)
    assert not (RETIRED_PYTHON_NAMES & set(text.split()))
    for name in RETIRED_PYTHON_NAMES:
        assert name not in text


def test_surviving_python_clis_have_standard_structure() -> None:
    for path in sorted(SCRIPTS_ROOT.glob("*.py")):
        if path.name == "audit_repository.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert ast.get_docstring(tree), f"{path} has no module docstring"
        assert any(
            isinstance(node, ast.FunctionDef) and node.name == "main"
            for node in tree.body
        ), f"{path} has no main()"
        assert 'if __name__ == "__main__":' in path.read_text(encoding="utf-8")


def test_surviving_python_clis_respond_to_help() -> None:
    for path in sorted(SCRIPTS_ROOT.glob("*.py")):
        if path.name == "audit_repository.py":
            continue
        result = subprocess.run(
            [sys.executable, str(path), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, f"{path}: {result.stderr}"


def test_study_list_is_deterministic() -> None:
    command = [sys.executable, "scripts/study.py", "list"]
    first = subprocess.run(
        command, cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout
    second = subprocess.run(
        command, cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout
    assert first == second


def test_study_plan_does_not_modify_repository_or_offer_execution() -> None:
    before = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    result = subprocess.run(
        [
            sys.executable,
            "scripts/study.py",
            "plan",
            "support_ladder",
            "--format",
            "json",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    after = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert before == after
    assert "--execute" not in result.stdout


def test_support_ladder_subcommands_are_complete_and_unique() -> None:
    expected = {
        "audit-supports",
        "audit-shells",
        "aggregate",
        "reliability",
        "breakpoints",
        "adjusted-breakpoints",
        "bootstrap",
        "synthesize",
    }
    assert set(COMMAND_MODULES) == expected
    assert len(COMMAND_MODULES) == len(set(COMMAND_MODULES))
    assert "all" not in COMMAND_MODULES

    for command in sorted(expected):
        result = subprocess.run(
            [sys.executable, "scripts/analyze_support_ladder.py", command, "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, f"{command}: {result.stderr}"


def test_generic_generator_declares_both_equations() -> None:
    source = (SCRIPTS_ROOT / "generate_data.py").read_text(encoding="utf-8")
    assert "load_generation_config" in source
    for equation in ("allen_cahn", "cahn_hilliard"):
        manifest_generation_configs = [
            path
            for manifest in _manifests()
            for path in manifest.get("data", {}).get("training", [])
            if equation in path
        ]
        assert manifest_generation_configs
