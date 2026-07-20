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
        "results/support_geometry/allen_cahn/support_ladder/geometry/"
        "support_level_audit.json"
    ),
    "audit-shells": (
        "results/support_geometry/allen_cahn/support_ladder/geometry/"
        "shell_audit.json"
    ),
    "aggregate": (
        "results/support_geometry/allen_cahn/support_ladder/rollouts/"
        "support_ladder_rollout_summary.json"
    ),
    "reliability": (
        "results/support_geometry/allen_cahn/support_ladder/reliability/"
        "support_ladder_reliability_summary.json"
    ),
    "breakpoints": (
        "results/support_geometry/allen_cahn/support_ladder/breakpoints/pooled/"
        "breakpoint_model_summary.json"
    ),
    "adjusted-breakpoints": (
        "results/support_geometry/allen_cahn/support_ladder/breakpoints/"
        "shell_adjusted/"
        "shell_adjusted_breakpoint_model_summary.json"
    ),
    "bootstrap": (
        "results/support_geometry/allen_cahn/support_ladder/breakpoints/bootstrap/"
        "shell_adjusted_breakpoint_bootstrap_summary.json"
    ),
    "synthesize": (
        "results/support_geometry/allen_cahn/support_ladder/synthesis/"
        "support_ladder_synthesis_summary.json"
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
