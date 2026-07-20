"""Run one named stage of the Allen--Cahn support-ladder analysis."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from phaseops.analysis.support_ladder import workflow

Handler = Callable[..., Path]
SUBCOMMANDS = (
    "audit-supports",
    "audit-shells",
    "aggregate",
    "reliability",
    "breakpoints",
    "adjusted-breakpoints",
    "bootstrap",
    "synthesize",
)


def _add_breakpoint_options(
    parser: argparse.ArgumentParser,
    *,
    seed: int,
) -> None:
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-segment-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=seed)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_supports = subparsers.add_parser(
        "audit-supports",
        help="Audit matched support-level datasets.",
    )
    audit_supports.set_defaults(handler=workflow.audit_supports)

    audit_shells = subparsers.add_parser(
        "audit-shells",
        help="Audit shells and frozen support distances.",
    )
    audit_shells.set_defaults(handler=workflow.audit_shells)

    aggregate = subparsers.add_parser(
        "aggregate",
        help="Aggregate support-ladder rollout results.",
    )
    aggregate.set_defaults(handler=workflow.aggregate_rollouts)

    reliability = subparsers.add_parser(
        "reliability",
        help="Run reliability-model analysis.",
    )
    reliability.add_argument("--n-paired-bootstrap", type=int, default=5000)
    reliability.add_argument("--n-correlation-bootstrap", type=int, default=2000)
    reliability.add_argument("--n-splits", type=int, default=5)
    reliability.add_argument("--seed", type=int, default=20260719)
    reliability.set_defaults(handler=workflow.run_reliability_analysis)

    breakpoints = subparsers.add_parser(
        "breakpoints",
        help="Run pooled breakpoint analysis.",
    )
    _add_breakpoint_options(breakpoints, seed=20260720)
    breakpoints.set_defaults(handler=workflow.run_pooled_breakpoint_analysis)

    adjusted = subparsers.add_parser(
        "adjusted-breakpoints",
        help="Run shell-adjusted breakpoint analysis.",
    )
    _add_breakpoint_options(adjusted, seed=20260721)
    adjusted.set_defaults(handler=workflow.run_adjusted_breakpoint_analysis)

    bootstrap = subparsers.add_parser(
        "bootstrap",
        help="Bootstrap selected adjusted breakpoints.",
    )
    bootstrap.add_argument("--n-bootstrap", type=int, default=1000)
    bootstrap.add_argument("--confidence-level", type=float, default=0.95)
    bootstrap.add_argument("--min-segment-size", type=int, default=64)
    bootstrap.add_argument("--max-breakpoint-candidates", type=int, default=128)
    bootstrap.add_argument("--seed", type=int, default=20260722)
    bootstrap.set_defaults(handler=workflow.run_breakpoint_bootstrap)

    synthesize = subparsers.add_parser(
        "synthesize",
        help="Synthesize final support-geometry evidence.",
    )
    synthesize.set_defaults(handler=workflow.synthesize_support_geometry)
    return parser


def main(argv: list[str] | None = None) -> Path:
    """Parse one subcommand, call its explicit workflow, and report its output."""
    args = _parser().parse_args(argv)
    values: dict[str, Any] = vars(args).copy()
    command = str(values.pop("command"))
    handler: Handler = values.pop("handler")
    output_path = handler(**values)
    print(f"Completed support-ladder command: {command}")
    print(f"Output: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
