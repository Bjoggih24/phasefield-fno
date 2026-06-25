"""Utilities for comparing rollout evaluations across methods."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_METRICS = [
    "model_final_relL2",
    "persistence_final_relL2",
    "model_over_persistence",
    "model_mean_relL2",
    "model_max_relL2_mean",
    "model_final_relL2_worst_traj",
    "model_max_relL2_worst_traj",
    "pred_energy_increase_mean",
    "pred_energy_increase_worst_traj",
    "pred_mass_drift_mean",
    "pred_mass_drift_worst_traj",
]


@dataclass(frozen=True)
class RolloutMethod:
    """A named method with a root directory containing rollout summaries."""

    name: str
    root: Path


def parse_method_spec(spec: str) -> RolloutMethod:
    """Parse a CLI method specification of the form name=path."""
    if "=" not in spec:
        raise ValueError(
            "Method specification must have the form name=path, "
            f"got {spec!r}."
        )

    name, raw_path = spec.split("=", maxsplit=1)
    name = name.strip()
    raw_path = raw_path.strip() 

    if not name:
        raise ValueError("Method name must be non-empty.")
    if not raw_path:
        raise ValueError("Method path must be non-empty.")

    return RolloutMethod(name=name, root=Path(raw_path))


def _safe_float(value: Any) -> float | None:
    """Convert a value to float, preserving missing values as None."""
    if value is None:
        return None

    try:
        return float(value)
    except TypeError:
        return None
    except ValueError:
        return None

    
def _safe_ratio(numerator: Any, denominator: Any) -> float | None:
    """Return numerator / denominator unless the denominator is missing or zero."""
    num = _safe_float(numerator)
    den = _safe_float(denominator)

    if num is None or den is None or den == 0.0:
        return None

    return num / den


def _extract_seed(seed_dir: str) -> int | None:
    """Extract integer seed from directory names such as seed6102."""
    match = re.fullmatch(r"seed(\d+)", seed_dir)

    if match is None:
        return None

    return int(match.group(1))


def _summary_location_parts(
    summary_path: Path,
    *,
    root: Path,
) -> tuple[int | None, str]:
    """
    Infer seed and evaluation dataset name from a rollout_summary path.

    Expected canonical layout:
        root / seed6102 / id / rollout_summary.json

    A seed-less layout is also allowed:
        root / id / rollout_summary.json
    """
    relative = summary_path.relative_to(root)
    parts = relative.parts

    if len(parts) < 2:
        raise ValueError(
            "Rollout summary path must include at least an evaluation "
            f"directory and filename, got {summary_path}."
        )

    if parts[-1] != "rollout_summary.json":
        raise ValueError(f"Expected rollout_summary.json, got {summary_path}.")

    if len(parts) >= 3:
        seed = _extract_seed(parts[-3])
        eval_dataset = parts[-2]
        return seed, eval_dataset

    return None, parts[-2]


def _row_from_summary(
    *,
    method: RolloutMethod,
    equation: str,
    summary_path: Path,
) -> dict[str, Any]:
    """Convert one rollout_summary.json file into a comparison row."""
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    seed, eval_dataset = _summary_location_parts(
        summary_path,
        root=method.root,
    )

    model_final = summary.get("model_relative_l2_final_mean")
    persistence_final = summary.get("persistence_relative_l2_final_mean")

    return {
        "method": method.name,
        "equation": equation,
        "seed": seed,
        "eval_dataset": eval_dataset,
        "split": summary.get("split"),
        "n_evaluated": summary.get("n_evaluated"),
        "checkpoint_epoch": summary.get("checkpoint_epoch"),
        "mass_projection": bool(summary.get("mass_projection", False)),
        "model_final_relL2": model_final,
        "persistence_final_relL2": persistence_final,
        "model_over_persistence": _safe_ratio(model_final, persistence_final),
        "model_mean_relL2": summary.get("model_relative_l2_mean_mean"),
        "model_max_relL2_mean": summary.get("model_relative_l2_max_mean"),
        "model_final_relL2_worst_traj": summary.get(
            "model_relative_l2_final_max"
        ),
        "model_max_relL2_worst_traj": summary.get("model_relative_l2_max_max"),
        "pred_energy_increase_mean": summary.get(
            "prediction_max_energy_increase_mean"
        ),
        "pred_energy_increase_worst_traj": summary.get(
            "prediction_max_energy_increase_max"
        ),
        "pred_mass_drift_mean": summary.get(
            "prediction_max_abs_mass_drift_mean"
        ),
        "pred_mass_drift_worst_traj": summary.get(
            "prediction_max_abs_mass_drift_max"
        ),
        "summary_path": str(summary_path),
    }


def collect_method_rows(
    *,
    method: RolloutMethod,
    equation: str,
) -> list[dict[str, Any]]:
    """Collect comparison rows for all rollout summaries under one method root."""
    if not method.root.exists():
        raise FileNotFoundError(f"Method root does not exist: {method.root}")

    summary_paths = sorted(method.root.glob("**/rollout_summary.json"))

    if not summary_paths:
        raise FileNotFoundError(
            f"No rollout_summary.json files found under {method.root}"
        )

    return [
        _row_from_summary(
            method=method,
            equation=equation,
            summary_path=summary_path,
        )
        for summary_path in summary_paths
    ]


def build_comparison_by_seed(
    *,
    methods: list[RolloutMethod],
    equation: str,
) -> pd.DataFrame:
    """Build a per-seed comparison table from rollout summaries."""
    if not methods:
        raise ValueError("At least one method is required.")

    rows: list[dict[str, Any]] = []

    for method in methods:
        rows.extend(collect_method_rows(method=method, equation=equation))

    df = pd.DataFrame(rows)

    sort_columns = ["equation", "eval_dataset", "method", "seed"]
    existing_sort_columns = [col for col in sort_columns if col in df.columns]

    return df.sort_values(existing_sort_columns).reset_index(drop=True)


def aggregate_comparison(
    by_seed: pd.DataFrame,
    *,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate a per-seed comparison table by equation/eval/method."""
    if by_seed.empty:
        raise ValueError("Cannot aggregate an empty comparison table.")

    metrics = metrics or DEFAULT_METRICS
    available_metrics = [metric for metric in metrics if metric in by_seed.columns]

    if not available_metrics:
        raise ValueError("None of the requested metrics are present in the table.")

    grouped = (
        by_seed.groupby(["equation", "eval_dataset", "method"])[available_metrics]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    grouped.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col
        for col in grouped.columns
    ]

    return grouped.sort_values(["equation", "eval_dataset", "method"]).reset_index(
        drop=True
    )
 

def compute_delta_vs_reference(
    aggregate: pd.DataFrame,
    *,
    reference_method: str,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Compute method deltas relative to a reference method."""
    if aggregate.empty:
        raise ValueError("Cannot compute deltas from an empty aggregate table.")

    metrics = metrics or [
        "model_final_relL2",
        "model_over_persistence",
        "pred_energy_increase_mean",
        "pred_mass_drift_mean",
    ]

    metric_mean_cols = [
        f"{metric}_mean" for metric in metrics if f"{metric}_mean" in aggregate
    ]

    if not metric_mean_cols:
        raise ValueError("No requested aggregate mean metric columns found.")

    index_cols = ["equation", "eval_dataset"]
    reference = aggregate[aggregate["method"] == reference_method]

    if reference.empty:
        raise ValueError(f"Reference method {reference_method!r} was not found.")

    reference_cols = index_cols + metric_mean_cols
    reference = reference[reference_cols].rename(
        columns={col: f"reference_{col}" for col in metric_mean_cols}
    )

    methods = aggregate[aggregate["method"] != reference_method]
    merged = methods.merge(reference, on=index_cols, how="left", validate="many_to_one")

    rows: list[dict[str, Any]] = []

    for _, row in merged.iterrows():
        out: dict[str, Any] = {
            "equation": row["equation"],
            "eval_dataset": row["eval_dataset"],
            "reference_method": reference_method,
            "method": row["method"],
        }

        for metric_col in metric_mean_cols:
            metric = metric_col.removesuffix("_mean")
            method_value = _safe_float(row.get(metric_col))
            reference_value = _safe_float(row.get(f"reference_{metric_col}"))

            out[f"reference_{metric}"] = reference_value
            out[f"method_{metric}"] = method_value

            if method_value is None or reference_value is None:
                out[f"{metric}_absolute_change"] = None
                out[f"{metric}_relative_change"] = None
                continue

            out[f"{metric}_absolute_change"] = method_value - reference_value

            if reference_value == 0.0:
                out[f"{metric}_relative_change"] = None
            else:
                out[f"{metric}_relative_change"] = (
                    method_value - reference_value
                ) / reference_value

        baseline_mass = _safe_float(out.get("reference_pred_mass_drift_mean"))
        method_mass = _safe_float(out.get("method_pred_mass_drift_mean"))

        if baseline_mass is None or method_mass is None or method_mass == 0.0:
            out["pred_mass_drift_reduction_factor"] = None
        else:
            out["pred_mass_drift_reduction_factor"] = baseline_mass / method_mass

        rows.append(out)

    return pd.DataFrame(rows).sort_values(
        ["equation", "eval_dataset", "method"]
    ).reset_index(drop=True)


def _format_number(value: Any, *, precision: int = 3) -> str:
    """Format numbers compactly for Markdown report tables."""
    value_float = _safe_float(value)

    if value_float is None or math.isnan(value_float):
        return ""

    if value_float == 0.0:
        return "0"

    return f"{value_float:.{precision}e}"


def _format_mean_std(row: pd.Series, metric: str) -> str:
    """Format aggregate mean ± std for one metric."""
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")

    if std is None or pd.isna(std):
        return _format_number(mean)

    return f"{_format_number(mean)} ± {_format_number(std)}"


def make_report_markdown_table(
    aggregate: pd.DataFrame,
    *,
    metrics: list[str] | None = None,
) -> str:
    """Create a compact Markdown table for Quarto/report use."""
    if aggregate.empty:
        raise ValueError("Cannot create a Markdown table from an empty dataframe.")

    metrics = metrics or [
        "model_final_relL2",
        "model_over_persistence",
        "pred_mass_drift_mean",
        "pred_energy_increase_mean",
    ]

    headers = ["Evaluation set", "Method"] + metrics
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in aggregate.iterrows():
        values = [
            str(row["eval_dataset"]),
            str(row["method"]),
            *[_format_mean_std(row, metric) for metric in metrics],
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines) + "\n"


def save_comparison_outputs(
    *,
    methods: list[RolloutMethod],
    equation: str,
    output_dir: str | Path,
    reference_method: str | None = None,
) -> dict[str, Path]:
    """Build and save rollout comparison CSV/Markdown outputs."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    by_seed = build_comparison_by_seed(methods=methods, equation=equation)
    aggregate = aggregate_comparison(by_seed)
    markdown_table = make_report_markdown_table(aggregate)

    by_seed_path = output_path / "comparison_by_seed.csv"
    aggregate_path = output_path / "comparison_mean_std.csv"
    markdown_path = output_path / "comparison_report_table.md"

    by_seed.to_csv(by_seed_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    markdown_path.write_text(markdown_table, encoding="utf-8")

    outputs = {
        "by_seed": by_seed_path,
        "mean_std": aggregate_path,
        "markdown": markdown_path,
    }

    if reference_method is not None:
        delta = compute_delta_vs_reference(
            aggregate,
            reference_method=reference_method,
        )
        delta_path = output_path / f"comparison_delta_vs_{reference_method}.csv"
        delta.to_csv(delta_path, index=False)
        outputs["delta"] = delta_path

    return outputs