"""Analysis utilities for experiment outputs."""

from phaseops.analysis.rollout_comparison import (
    DEFAULT_METRICS,
    RolloutMethod,
    aggregate_comparison,
    build_comparison_by_seed,
    compute_delta_vs_reference,
    make_report_markdown_table,
    parse_method_spec,
    save_comparison_outputs,
)

__all__ = [
    "DEFAULT_METRICS",
    "RolloutMethod",
    "aggregate_comparison",
    "build_comparison_by_seed",
    "compute_delta_vs_reference",
    "make_report_markdown_table",
    "parse_method_spec",
    "save_comparison_outputs",
]
