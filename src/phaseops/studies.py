"""Deterministic, read-only planning for declarative experiment studies."""

from __future__ import annotations

import argparse
import glob
import json
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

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


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return value


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    """Load the study registry without importing numerical dependencies."""
    return _load_yaml_mapping(Path(path))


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
        return _load_yaml_mapping(candidate)

    registry = Path(registry_path)
    for path in _manifest_entries(registry):
        manifest = _load_yaml_mapping(path)
        if study in {manifest.get("study_id"), path.name, path.stem}:
            return manifest
    raise KeyError(f"Unknown study: {study}")


def list_studies(registry_path: str | Path = DEFAULT_REGISTRY) -> tuple[str, ...]:
    """Return all registered study ids in deterministic order."""
    ids = {
        str(_load_yaml_mapping(path)["study_id"])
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
    config = _load_yaml_mapping(repo_root / config_path)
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


def _is_complete(command: CommandSpec, repo_root: Path) -> bool:
    return (
        command.expected_output is not None
        and (repo_root / command.expected_output).exists()
    )


def _plan_json(commands: tuple[CommandSpec, ...], repo_root: Path) -> str:
    payload = []
    for command in commands:
        item = asdict(command)
        item["argv"] = list(command.argv)
        item["complete"] = _is_complete(command, repo_root)
        payload.append(item)
    return json.dumps(payload, indent=2, sort_keys=True)


def _human_plan(
    study_id: str,
    manifest: dict[str, Any],
    commands: tuple[CommandSpec, ...],
    repo_root: Path,
) -> str:
    expanded = expand_config_sets(manifest, repo_root)
    lines = [f"Study: {study_id}", ""]
    for section in ("generation", "training", "evaluation"):
        if section in expanded:
            lines.append(f"{section.title()} configs: {len(expanded[section])}")
    comparisons = _comparisons(manifest)
    if comparisons:
        lines.append(f"Comparisons: {len(comparisons)}")
    analysis = manifest.get("analysis_workflow", ())
    if analysis:
        lines.append(f"Analysis commands: {len(analysis)}")

    for section in PLAN_SECTIONS:
        selected = [command for command in commands if command.section == section]
        if not selected:
            continue
        lines.extend(("", section))
        for command in selected:
            state = "complete" if _is_complete(command, repo_root) else "pending"
            lines.append(f"  [{state}] {shlex.join(command.argv)}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("list", help="List registered study ids.")

    show = subparsers.add_parser("show", help="Show one study manifest.")
    show.add_argument("study_id")

    plan = subparsers.add_parser("plan", help="Print commands without executing them.")
    plan.add_argument("study_id")
    plan.add_argument("--section", choices=PLAN_SECTIONS)
    plan.add_argument("--format", choices=("human", "json"), default="human")
    return parser


def main(argv: list[str] | None = None) -> str:
    """Render the read-only study inspection CLI response."""
    args = _parser().parse_args(argv)
    if args.action == "list":
        return "\n".join(list_studies())

    manifest = load_manifest(args.study_id)
    if args.action == "show":
        return yaml.safe_dump(manifest, sort_keys=False).rstrip()

    commands = build_study_plan(manifest)
    if args.section:
        commands = tuple(
            command for command in commands if command.section == args.section
        )
    if args.format == "json":
        return _plan_json(commands, REPO_ROOT)
    return _human_plan(str(manifest["study_id"]), manifest, commands, REPO_ROOT)
