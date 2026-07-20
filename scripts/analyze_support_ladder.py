"""Run one named stage of the Allen--Cahn support-ladder analysis."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable

COMMAND_MODULES = {
    "audit-supports": "supports",
    "audit-shells": "shells",
    "aggregate": "aggregate",
    "reliability": "reliability",
    "breakpoints": "breakpoints",
    "adjusted-breakpoints": "adjusted_breakpoints",
    "bootstrap": "bootstrap",
    "synthesize": "synthesize",
}
NO_OPTION_COMMANDS = {"audit-supports", "audit-shells", "aggregate", "synthesize"}

PRIMARY_OUTPUTS = {
    "audit-supports": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "support_level_audit.json"
    ),
    "audit-shells": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/" "shell_audit.json"
    ),
    "aggregate": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "rollout_analysis/formal_ladder_rollout_summary.json"
    ),
    "reliability": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "rollout_analysis/inference/formal_ladder_inference_summary.json"
    ),
    "breakpoints": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "rollout_analysis/inference/breakpoints/breakpoint_model_summary.json"
    ),
    "adjusted-breakpoints": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "rollout_analysis/inference/breakpoints/"
        "shell_adjusted_breakpoint_model_summary.json"
    ),
    "bootstrap": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "rollout_analysis/inference/breakpoints/"
        "shell_adjusted_breakpoint_bootstrap_summary.json"
    ),
    "synthesize": (
        "results/analysis/support_geometry/allen_cahn/formal_ladder/"
        "rollout_analysis/synthesis/formal_ladder_support_geometry_summary.json"
    ),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=tuple(COMMAND_MODULES))
    return parser


def _runner(command: str) -> Callable[[], None]:
    module = importlib.import_module(
        f"phaseops.analysis._support_ladder_commands.{COMMAND_MODULES[command]}"
    )
    return module.main


def main() -> None:
    raw_args = sys.argv[1:]
    args = _parser().parse_args(raw_args[:1])
    forwarded = raw_args[1:]
    if args.command in NO_OPTION_COMMANDS and forwarded:
        if forwarded in (["-h"], ["--help"]):
            print(f"usage: {sys.argv[0]} {args.command}")
            print("\nThis command has no command-specific options.")
            return
        _parser().error(
            f"unrecognized arguments for {args.command}: {' '.join(forwarded)}"
        )
    original_argv = sys.argv
    try:
        sys.argv = [f"{original_argv[0]} {args.command}", *forwarded]
        _runner(args.command)()
    finally:
        sys.argv = original_argv
    print(f"Completed support-ladder command: {args.command}")
    print(f"Output: {PRIMARY_OUTPUTS[args.command]}")


if __name__ == "__main__":
    main()
