"""Inspect study manifests and plan commands without executing experiments."""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import asdict

import yaml

from phaseops.studies import (
    PLAN_SECTIONS,
    CommandSpec,
    build_study_plan,
    expand_config_sets,
    is_complete,
    list_studies,
    load_manifest,
)


def _plan_json(commands: tuple[CommandSpec, ...]) -> str:
    payload = []
    for command in commands:
        item = asdict(command)
        item["argv"] = list(command.argv)
        item["complete"] = is_complete(command)
        payload.append(item)
    return json.dumps(payload, indent=2, sort_keys=True)


def _render_text_plan(
    study_id: str,
    manifest: dict[str, object],
    commands: tuple[CommandSpec, ...],
) -> str:
    expanded = expand_config_sets(manifest)
    lines = [f"Study: {study_id}", ""]
    for section in ("generation", "training", "evaluation"):
        if section in expanded:
            lines.append(f"{section.title()} configs: {len(expanded[section])}")
    comparisons = [command for command in commands if command.section == "comparison"]
    if comparisons:
        lines.append(f"Comparisons: {len(comparisons)}")
    analysis = [command for command in commands if command.section == "analysis"]
    if analysis:
        lines.append(f"Analysis commands: {len(analysis)}")

    for section in PLAN_SECTIONS:
        selected = [command for command in commands if command.section == section]
        if not selected:
            continue
        lines.extend(("", section))
        for command in selected:
            state = "complete" if is_complete(command) else "pending"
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


def render(argv: list[str] | None = None) -> str:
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
        return _plan_json(commands)
    return _render_text_plan(str(manifest["study_id"]), manifest, commands)


def main() -> None:
    """Print the manifest-aware, read-only study planner response."""
    print(render())


if __name__ == "__main__":
    main()
