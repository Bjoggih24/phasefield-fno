"""Deterministic, read-only planning for declarative experiment studies."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phaseops.config import load_yaml_mapping
from phaseops.paths import DEFAULT_PATHS

REPO_ROOT = DEFAULT_PATHS.repo_root
DEFAULT_REGISTRY = DEFAULT_PATHS.configs_root / "studies" / "registry.yaml"
PLAN_SECTIONS = ("generation", "training", "evaluation", "comparison", "analysis")


@dataclass(frozen=True)
class CommandSpec:
    """One command in a study plan and the artifact that marks it complete."""

    section: str
    label: str
    argv: tuple[str, ...]
    expected_output: str | None = None


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    """Load the study registry without importing numerical dependencies."""
    return load_yaml_mapping(path)


def _manifest_entries(registry_path: Path) -> tuple[Path, ...]:
    registry = load_registry(registry_path)
    entries = registry.get("manifests")
    if not isinstance(entries, list) or not all(
        isinstance(item, str) for item in entries
    ):
        raise ValueError("Study registry 'manifests' must be a list of filenames.")
    return tuple(registry_path.parent / item for item in entries)


def load_manifest(
    study: str | Path,
    registry_path: str | Path = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    """Load a registered manifest by study id, filename, or explicit path."""
    candidate = Path(study)
    if candidate.is_file():
        return load_yaml_mapping(candidate)

    registry = Path(registry_path)
    for path in _manifest_entries(registry):
        manifest = load_yaml_mapping(path)
        if study in {manifest.get("study_id"), path.name, path.stem}:
            return manifest
    raise KeyError(f"Unknown study: {study}")


def list_studies(registry_path: str | Path = DEFAULT_REGISTRY) -> tuple[str, ...]:
    """Return all registered study ids in deterministic order."""
    ids = {
        str(load_yaml_mapping(path)["study_id"])
        for path in _manifest_entries(Path(registry_path))
    }
    return tuple(sorted(ids))


def expand_config_sets(
    manifest: dict[str, Any],
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, tuple[str, ...]]:
    """Expand each declared config path or glob into sorted repository paths."""
    root = Path(repo_root)
    expanded: dict[str, tuple[str, ...]] = {}
    config_sets = manifest.get("config_sets", {})
    if not isinstance(config_sets, dict):
        raise ValueError("Manifest 'config_sets' must be a mapping.")

    for section in sorted(config_sets):
        patterns = config_sets[section]
        if not isinstance(patterns, list) or not all(
            isinstance(pattern, str) for pattern in patterns
        ):
            raise ValueError(f"Config set {section!r} must be a list of paths.")
        matches: set[str] = set()
        for pattern in patterns:
            absolute_pattern = str(root / pattern)
            for match in glob.glob(absolute_pattern, recursive=True):
                path = Path(match)
                if path.is_file():
                    matches.add(path.relative_to(root).as_posix())
        expanded[section] = tuple(sorted(matches))
    return expanded


def _runner(manifest: dict[str, Any], section: str) -> str:
    runners = manifest.get("runners", {})
    if not isinstance(runners, dict) or not isinstance(runners.get(section), str):
        raise ValueError(f"Study has config set {section!r} but no compatible runner.")
    return str(runners[section])


def _config_output(config_path: str, section: str, repo_root: Path) -> str:
    config = load_yaml_mapping(repo_root / config_path)
    if section == "generation":
        return str(config["output_path"])
    output_dir = str(config["output_dir"])
    if section == "training":
        return f"{output_dir}/best_model.pt"
    if section == "evaluation":
        return f"{output_dir}/rollout_summary.json"
    raise ValueError(f"Unsupported config section: {section}")


def _build_config_commands(
    manifest: dict[str, Any],
    section: str,
    repo_root: str | Path,
) -> tuple[CommandSpec, ...]:
    root = Path(repo_root)
    configs = expand_config_sets(manifest, root).get(section, ())
    if not configs:
        return ()
    runner = _runner(manifest, section)
    return tuple(
        CommandSpec(
            section=section,
            label=config,
            argv=("python", runner, "--config", config),
            expected_output=_config_output(config, section, root),
        )
        for config in configs
    )


def build_generation_commands(
    manifest: dict[str, Any], repo_root: str | Path = REPO_ROOT
) -> tuple[CommandSpec, ...]:
    """Build generation commands declared by a study manifest."""
    return _build_config_commands(manifest, "generation", repo_root)


def build_training_commands(
    manifest: dict[str, Any], repo_root: str | Path = REPO_ROOT
) -> tuple[CommandSpec, ...]:
    """Build training commands declared by a study manifest."""
    return _build_config_commands(manifest, "training", repo_root)


def build_evaluation_commands(
    manifest: dict[str, Any], repo_root: str | Path = REPO_ROOT
) -> tuple[CommandSpec, ...]:
    """Build evaluation commands declared by a study manifest."""
    return _build_config_commands(manifest, "evaluation", repo_root)


def _comparisons(manifest: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    value = manifest.get("comparisons", manifest.get("comparison", []))
    if isinstance(value, dict):
        return (value,)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("Manifest comparisons must be a mapping or list of mappings.")
    return tuple(value)


def build_comparison_commands(manifest: dict[str, Any]) -> tuple[CommandSpec, ...]:
    """Build comparison commands with manifest-declared method membership."""
    methods = manifest.get("methods", {})
    if not isinstance(methods, dict):
        raise ValueError("Manifest 'methods' must be a mapping.")

    commands: list[CommandSpec] = []
    for index, comparison in enumerate(_comparisons(manifest)):
        name = str(comparison.get("name", f"comparison_{index + 1}"))
        argv = ["python", str(comparison["command"])]
        for method_name in comparison["methods"]:
            method = methods[method_name]
            if not isinstance(method, dict) or "rollout_root" not in method:
                raise ValueError(
                    f"Comparison method {method_name!r} has no rollout_root."
                )
            argv.extend(("--method", f"{method_name}={method['rollout_root']}"))
        argv.extend(("--equation", str(comparison["equation"])))
        reference = comparison.get("reference_method")
        if reference is not None:
            argv.extend(("--reference-method", str(reference)))
        output_dir = str(comparison["output_dir"])
        argv.extend(("--output-dir", output_dir))
        commands.append(
            CommandSpec(
                section="comparison",
                label=name,
                argv=tuple(argv),
                expected_output=f"{output_dir}/comparison_report_table.md",
            )
        )
    return tuple(commands)


def build_analysis_commands(manifest: dict[str, Any]) -> tuple[CommandSpec, ...]:
    """Build explicitly declared analysis workflow commands."""
    workflow = manifest.get("analysis_workflow", [])
    if not isinstance(workflow, list):
        raise ValueError("Manifest 'analysis_workflow' must be a list.")
    commands = []
    for item in workflow:
        if not isinstance(item, dict) or not isinstance(item.get("command"), list):
            raise ValueError("Each analysis workflow item must declare a command list.")
        commands.append(
            CommandSpec(
                section="analysis",
                label=str(item["name"]),
                argv=tuple(str(part) for part in item["command"]),
                expected_output=str(item["output"]),
            )
        )
    return tuple(commands)


def build_study_plan(
    manifest: dict[str, Any],
    repo_root: str | Path = REPO_ROOT,
) -> tuple[CommandSpec, ...]:
    """Build all study commands in a stable, dependency-aware section order."""
    return (
        *build_generation_commands(manifest, repo_root),
        *build_training_commands(manifest, repo_root),
        *build_evaluation_commands(manifest, repo_root),
        *build_comparison_commands(manifest),
        *build_analysis_commands(manifest),
    )


def is_complete(command: CommandSpec, repo_root: str | Path = REPO_ROOT) -> bool:
    """Return whether a command's declared completion artifact exists."""
    root = Path(repo_root)
    return (
        command.expected_output is not None
        and (root / command.expected_output).exists()
    )
