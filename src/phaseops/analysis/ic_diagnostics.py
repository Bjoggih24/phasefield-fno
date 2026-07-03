"""Initial-condition subgroup diagnostics for rollout evaluations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_SUBGROUP_METRICS = [
    "model_relative_l2_final",
    "persistence_relative_l2_final",
    "model_over_persistence_final",
    "model_relative_l2_mean",
    "model_relative_l2_max",
    "prediction_max_abs_mass_drift",
    "prediction_max_energy_increase",
]


@dataclass(frozen=True)
class DiagnosticMethod:
    """A named method root containing rollout_metrics.csv files."""

    name: str
    root: Path


def parse_diagnostic_method_spec(spec: str) -> DiagnosticMethod:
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

    return DiagnosticMethod(name=name, root=Path(raw_path))


def _extract_seed(path_part: str) -> int | None:
    """Extract integer seed from directory names such as seed5101."""
    match = re.fullmatch(r"seed(\d+)", path_part)

    if match is None:
        return None

    return int(match.group(1))


def _location_from_metrics_path(
    metrics_path: Path,
    *,
    root: Path,
) -> tuple[int | None, str]:
    """
    Infer seed and evaluation dataset from a rollout_metrics.csv path.

    Expected canonical layout:
        root / seed5101 / ood_initial_conditions / rollout_metrics.csv

    A seed-less layout is also allowed:
        root / ood_initial_conditions / rollout_metrics.csv
    """
    relative = metrics_path.relative_to(root)
    parts = relative.parts

    if len(parts) < 2:
        raise ValueError(
            "rollout_metrics.csv path must include at least an evaluation "
            f"directory and filename, got {metrics_path}."
        )

    if parts[-1] != "rollout_metrics.csv":
        raise ValueError(f"Expected rollout_metrics.csv, got {metrics_path}.")

    if len(parts) >= 3:
        seed = _extract_seed(parts[-3])
        eval_dataset = parts[-2]
        return seed, eval_dataset

    return None, parts[-2]


def _safe_ratio(numerator: Any, denominator: Any) -> float | None:
    """Return numerator / denominator unless the denominator is missing or zero."""
    if numerator is None or denominator is None:
        return None

    try:
        num = float(numerator)
        den = float(denominator)
    except TypeError:
        return None
    except ValueError:
        return None

    if den == 0.0:
        return None

    return num / den


def collect_ic_metric_rows(
    *,
    method: DiagnosticMethod,
    equation: str,
    eval_dataset: str = "ood_initial_conditions",
) -> pd.DataFrame:
    """Collect per-trajectory rollout metrics for one method."""
    if not method.root.exists():
        raise FileNotFoundError(f"Method root does not exist: {method.root}")

    metrics_paths = sorted(method.root.glob(f"**/{eval_dataset}/rollout_metrics.csv"))

    if not metrics_paths:
        raise FileNotFoundError(
            f"No {eval_dataset}/rollout_metrics.csv files found under "
            f"{method.root}."
        )

    frames: list[pd.DataFrame] = []

    for metrics_path in metrics_paths:
        seed, found_eval_dataset = _location_from_metrics_path(
            metrics_path,
            root=method.root,
        )

        df = pd.read_csv(metrics_path)
        df.insert(0, "method", method.name)
        df.insert(1, "equation", equation)
        df.insert(2, "seed", seed)
        df.insert(3, "eval_dataset", found_eval_dataset)
        df.insert(4, "metrics_path", str(metrics_path))

        if "ic_kind" not in df.columns:
            df["ic_kind"] = "unknown"

        if (
            "model_relative_l2_final" in df.columns
            and "persistence_relative_l2_final" in df.columns
        ):
            df["model_over_persistence_final"] = [
                _safe_ratio(model, persistence)
                for model, persistence in zip(
                    df["model_relative_l2_final"],
                    df["persistence_relative_l2_final"],
                    strict=True,
                )
            ]

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def build_ic_diagnostics_by_trajectory(
    *,
    methods: list[DiagnosticMethod],
    equation: str,
    eval_dataset: str = "ood_initial_conditions",
) -> pd.DataFrame:
    """Build a combined per-trajectory diagnostic table."""
    if not methods:
        raise ValueError("At least one method is required.")

    frames = [
        collect_ic_metric_rows(
            method=method,
            equation=equation,
            eval_dataset=eval_dataset,
        )
        for method in methods
    ]

    combined = pd.concat(frames, ignore_index=True)

    sort_columns = [
        "equation",
        "eval_dataset",
        "ic_kind",
        "method",
        "seed",
        "trajectory_index",
    ]
    existing_sort_columns = [col for col in sort_columns if col in combined.columns]

    return combined.sort_values(existing_sort_columns).reset_index(drop=True)


def aggregate_ic_diagnostics(
    by_trajectory: pd.DataFrame,
    *,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate per-trajectory diagnostics by method and initial-condition kind."""
    if by_trajectory.empty:
        raise ValueError("Cannot aggregate an empty diagnostics table.")

    metrics = metrics or DEFAULT_SUBGROUP_METRICS
    available_metrics = [metric for metric in metrics if metric in 
                        by_trajectory.columns]

    if not available_metrics:
        raise ValueError("None of the requested metrics are present.")

    group_cols = ["equation", "eval_dataset", "ic_kind", "method"]

    grouped = (
        by_trajectory.groupby(group_cols)[available_metrics]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )

    grouped.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col
        for col in grouped.columns
    ]

    return grouped.sort_values(group_cols).reset_index(drop=True)


def compute_ic_delta_vs_reference(
    aggregate: pd.DataFrame,
    *,
    reference_method: str,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Compute subgroup-level deltas versus a reference method."""
    if aggregate.empty:
        raise ValueError("Cannot compute deltas from an empty aggregate table.")

    metrics = metrics or [
        "model_relative_l2_final",
        "model_over_persistence_final",
        "prediction_max_abs_mass_drift",
        "prediction_max_energy_increase",
    ]

    metric_mean_cols = [
        f"{metric}_mean" for metric in metrics if f"{metric}_mean" in aggregate.columns
    ]

    if not metric_mean_cols:
        raise ValueError("No requested aggregate mean metric columns found.")

    index_cols = ["equation", "eval_dataset", "ic_kind"]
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
            "ic_kind": row["ic_kind"],
            "reference_method": reference_method,
            "method": row["method"],
        }

        for metric_col in metric_mean_cols:
            metric = metric_col.removesuffix("_mean")
            method_value = row.get(metric_col)
            reference_value = row.get(f"reference_{metric_col}")

            method_float = None if pd.isna(method_value) else float(method_value)
            reference_float = (
                None if pd.isna(reference_value) else float(reference_value)
            )

            out[f"reference_{metric}"] = reference_float
            out[f"method_{metric}"] = method_float

            if method_float is None or reference_float is None:
                out[f"{metric}_absolute_change"] = None
                out[f"{metric}_relative_change"] = None
                continue

            out[f"{metric}_absolute_change"] = method_float - reference_float

            if reference_float == 0.0:
                out[f"{metric}_relative_change"] = None
            else:
                out[f"{metric}_relative_change"] = (
                    method_float - reference_float
                ) / reference_float

        rows.append(out)

    return pd.DataFrame(rows).sort_values(
        ["equation", "eval_dataset", "ic_kind", "method"]
    ).reset_index(drop=True)


def worst_trajectories(
    by_trajectory: pd.DataFrame,
    *,
    metric: str = "model_relative_l2_final",
    n: int = 10,
) -> pd.DataFrame:
    """Return the worst trajectories per method according to a metric."""
    if metric not in by_trajectory.columns:
        raise ValueError(f"Metric {metric!r} not present in diagnostics table.")

    if n <= 0:
        raise ValueError("n must be positive.")

    rows = []

    for method, group in by_trajectory.groupby("method"):
        selected = group.sort_values(metric, ascending=False).head(n).copy()
        selected.insert(0, "rank_within_method", range(1, len(selected) + 1))
        selected["method"] = method
        rows.append(selected)

    return pd.concat(rows, ignore_index=True)


def _format_number(value: Any, *, precision: int = 3) -> str:
    """Format numbers compactly for Markdown tables."""
    if value is None:
        return ""

    try:
        value_float = float(value)
    except TypeError:
        return ""
    except ValueError:
        return ""

    if math.isnan(value_float):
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


def make_ic_markdown_table(
    aggregate: pd.DataFrame,
    *,
    metrics: list[str] | None = None,
) -> str:
    """Create a compact Markdown subgroup diagnostics table."""
    if aggregate.empty:
        raise ValueError("Cannot create a Markdown table from an empty dataframe.")

    metrics = metrics or [
        "model_relative_l2_final",
        "model_over_persistence_final",
        "prediction_max_abs_mass_drift",
        "prediction_max_energy_increase",
    ]

    headers = ["IC kind", "Method", "n"] + metrics
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in aggregate.iterrows():
        count_col = "model_relative_l2_final_count"
        n_value = row.get(count_col, "")

        values = [
            str(row["ic_kind"]),
            str(row["method"]),
            str(int(n_value)) if not pd.isna(n_value) else "",
            *[_format_mean_std(row, metric) for metric in metrics],
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines) + "\n"


def save_ic_diagnostic_outputs(
    *,
    methods: list[DiagnosticMethod],
    equation: str,
    output_dir: str | Path,
    eval_dataset: str = "ood_initial_conditions",
    reference_method: str | None = None,
) -> dict[str, Path]:
    """Build and save IC subgroup diagnostic outputs."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    by_trajectory = build_ic_diagnostics_by_trajectory(
        methods=methods,
        equation=equation,
        eval_dataset=eval_dataset,
    )
    aggregate = aggregate_ic_diagnostics(by_trajectory)
    markdown_table = make_ic_markdown_table(aggregate)
    worst = worst_trajectories(by_trajectory)

    by_trajectory_path = output_path / "ic_diagnostics_by_trajectory.csv"
    aggregate_path = output_path / "ic_diagnostics_mean_std.csv"
    markdown_path = output_path / "ic_diagnostics_report_table.md"
    worst_path = output_path / "ic_diagnostics_worst_trajectories.csv"

    by_trajectory.to_csv(by_trajectory_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    markdown_path.write_text(markdown_table, encoding="utf-8")
    worst.to_csv(worst_path, index=False)

    outputs = {
        "by_trajectory": by_trajectory_path,
        "mean_std": aggregate_path,
        "markdown": markdown_path,
        "worst": worst_path,
    }

    if reference_method is not None:
        delta = compute_ic_delta_vs_reference(
            aggregate,
            reference_method=reference_method,
        )
        delta_path = output_path / f"ic_diagnostics_delta_vs_{reference_method}.csv"
        delta.to_csv(delta_path, index=False)
        outputs["delta"] = delta_path

    return outputs