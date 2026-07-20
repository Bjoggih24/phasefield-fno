"""Aggregate formal Allen--Cahn ladder rollouts and join frozen geometry."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from phaseops.analysis._support_ladder_commands import emit as _emit
from phaseops.analysis.formal_ladder_results import (
    DEFAULT_SHELLS,
    DEFAULT_SUPPORT_LEVELS,
    adjacent_support_comparisons,
    aggregate_rollouts_by_trajectory,
    join_rollouts_with_distances,
    load_formal_ladder_distances,
    load_formal_ladder_rollouts,
    pivot_support_shell_matrix,
    summarize_by_support_seed_shell,
    summarize_by_support_shell,
    summarize_distance_error_correlations,
)
from phaseops.paths import DEFAULT_PATHS

ROLLOUT_ROOT = DEFAULT_PATHS.artifacts_root / "rollouts/support_ladder/allen_cahn"

RESULT_ROOT = DEFAULT_PATHS.results_root / "support_geometry/allen_cahn/support_ladder"

DISTANCE_PATH = RESULT_ROOT / "geometry/shell_support_distances.csv"

OUTPUT_DIR = RESULT_ROOT / "rollouts"


def save_csv(
    table: pd.DataFrame,
    filename: str,
) -> None:
    table.to_csv(
        OUTPUT_DIR / filename,
        index=False,
    )


def save_matrix(
    matrix: pd.DataFrame,
    filename: str,
) -> None:
    matrix.to_csv(OUTPUT_DIR / filename)


def json_records(
    table: pd.DataFrame,
) -> list[dict[str, Any]]:
    return json.loads(
        table.to_json(
            orient="records",
            double_precision=15,
        )
    )


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    _emit("Loading 60 formal-ladder rollout evaluations...")

    rollouts = load_formal_ladder_rollouts(ROLLOUT_ROOT)

    _emit("Loading frozen shell-to-support distances...")

    distances = load_formal_ladder_distances(DISTANCE_PATH)

    _emit("Joining model errors with frozen geometry...")

    joined = join_rollouts_with_distances(
        rollouts,
        distances,
    )

    save_csv(
        joined,
        "support_ladder_rollouts_by_seed.csv",
    )

    _emit("Averaging trajectory metrics across model seeds...")

    trajectories = aggregate_rollouts_by_trajectory(joined)

    save_csv(
        trajectories,
        "support_ladder_rollouts_by_trajectory.csv",
    )

    seed_summary = summarize_by_support_seed_shell(joined)

    save_csv(
        seed_summary,
        "summary_by_support_seed_shell.csv",
    )

    support_shell_summary = summarize_by_support_shell(trajectories)

    save_csv(
        support_shell_summary,
        "summary_by_support_shell.csv",
    )

    comparisons = adjacent_support_comparisons(trajectories)

    save_csv(
        comparisons,
        "adjacent_support_comparisons.csv",
    )

    correlations_by_support = summarize_distance_error_correlations(
        trajectories,
        group_columns=("support_level",),
    )

    save_csv(
        correlations_by_support,
        "distance_error_correlations_by_support.csv",
    )

    correlations_by_support_shell = summarize_distance_error_correlations(
        trajectories,
        group_columns=(
            "support_level",
            "shell",
        ),
    )

    save_csv(
        correlations_by_support_shell,
        "distance_error_correlations_by_support_shell.csv",
    )

    matrix_columns = {
        "final_error_mean": ("final_error_mean_matrix.csv"),
        "final_error_median": ("final_error_median_matrix.csv"),
        "final_error_q95": ("final_error_q95_matrix.csv"),
        "time_mean_error_mean": ("time_mean_error_matrix.csv"),
        "max_over_time_error_mean": ("max_over_time_error_matrix.csv"),
        "distance_median": ("distance_median_matrix.csv"),
        "prediction_energy_final_abs_error_mean": ("energy_final_abs_error_matrix.csv"),
    }

    matrices: dict[str, pd.DataFrame] = {}

    for value_column, filename in matrix_columns.items():
        matrix = pivot_support_shell_matrix(
            support_shell_summary,
            value_column=value_column,
        )

        matrices[value_column] = matrix

        save_matrix(
            matrix,
            filename,
        )

    best_final_rows = (
        support_shell_summary.loc[
            support_shell_summary.groupby("shell")["final_error_mean"].idxmin()
        ]
        .sort_values("shell")
        .reset_index(drop=True)
    )

    best_time_mean_rows = (
        support_shell_summary.loc[
            support_shell_summary.groupby("shell")["time_mean_error_mean"].idxmin()
        ]
        .sort_values("shell")
        .reset_index(drop=True)
    )

    summary = {
        "analysis": "support_ladder_rollout_aggregation",
        "status": "complete",
        "n_rollout_seed_rows": int(len(joined)),
        "n_seed_averaged_trajectory_rows": int(len(trajectories)),
        "n_support_seed_shell_groups": int(len(seed_summary)),
        "n_support_shell_groups": int(len(support_shell_summary)),
        "n_adjacent_comparisons": int(len(comparisons)),
        "support_levels": list(DEFAULT_SUPPORT_LEVELS),
        "shells": list(DEFAULT_SHELLS),
        "primary_distance": ("support_distance_knn_mean"),
        "best_support_by_shell_final_error": (
            json_records(
                best_final_rows[
                    [
                        "shell",
                        "support_level",
                        "final_error_mean",
                        "final_error_median",
                        "final_error_q95",
                        "distance_median",
                    ]
                ]
            )
        ),
        "best_support_by_shell_time_mean_error": (
            json_records(
                best_time_mean_rows[
                    [
                        "shell",
                        "support_level",
                        "time_mean_error_mean",
                        "time_mean_error_q95",
                        "distance_median",
                    ]
                ]
            )
        ),
        "distance_error_correlations_by_support": (
            json_records(correlations_by_support)
        ),
        "selection_status": (
            "Formal error and frozen-distance "
            "tables created; inferential reliability "
            "analysis not yet fitted."
        ),
    }

    summary_path = OUTPUT_DIR / "support_ladder_rollout_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    _emit()
    _emit("=" * 88)
    _emit("Allen--Cahn formal-ladder rollout " "aggregation complete")
    _emit("=" * 88)
    _emit(f"Per-seed trajectory rows:   {len(joined)}")
    _emit("Seed-averaged trajectories: " f"{len(trajectories)}")
    _emit(f"Support-shell cells:        " f"{len(support_shell_summary)}")
    _emit()
    _emit("Mean final relative error:")
    _emit(
        matrices["final_error_mean"].to_string(
            float_format=lambda value: (f"{value:.6g}")
        )
    )
    _emit()
    _emit("Mean maximum-over-time relative error:")
    _emit(
        matrices["max_over_time_error_mean"].to_string(
            float_format=lambda value: (f"{value:.6g}")
        )
    )
    _emit()
    _emit("Frozen-distance Spearman correlations:")
    _emit(
        correlations_by_support.to_string(
            index=False,
            float_format=lambda value: (f"{value:.4f}"),
        )
    )
    _emit()
    _emit(f"Output directory: {OUTPUT_DIR}")
    _emit(f"Summary:          {summary_path}")


if __name__ == "__main__":
    main()
