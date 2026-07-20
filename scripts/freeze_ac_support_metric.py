"""Freeze the selected Allen--Cahn support metric."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEVELOPMENT_COMMIT = "454b6bbebdb2970c82f2b54286e652b45cba61d2"

PRIMARY_CANDIDATE_KEY = "reduced__family__raw_knn_mean"

PRIMARY_FEATURE_COLUMNS: tuple[str, ...] = (
    "hf_ratio",
    "gradient_l2",
    "spectral_k95",
    "max_abs",
    "mean",
)

SECONDARY_CANDIDATE_KEYS: tuple[str, ...] = (
    "spectral__family__raw_knn_mean",
    "direct_hf_ratio__direct_feature",
    "direct_spectral_k95__direct_feature",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=Path("results/analysis/support_geometry/allen_cahn"),
    )

    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file does not exist: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")

    table = pd.read_csv(path, low_memory=False)

    if table.empty:
        raise ValueError(f"Required CSV file is empty: {path}")

    return table


def json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()

    if pd.isna(value):
        return None

    return value


def unique_record(
    table: pd.DataFrame,
    *,
    candidate_key: str,
    table_name: str,
) -> dict[str, Any]:
    if "candidate_key" not in table.columns:
        raise ValueError(f"{table_name} does not contain candidate_key.")

    matches = table.loc[table["candidate_key"] == candidate_key]

    if len(matches) != 1:
        raise ValueError(
            f"{table_name} must contain exactly one row for "
            f"{candidate_key!r}; found {len(matches)}."
        )

    return {column: json_value(value) for column, value in matches.iloc[0].items()}


def main() -> None:
    args = parse_args()

    root = args.analysis_root
    candidate_dir = root / "metric_candidates"
    comparison_dir = root / "metric_comparison"

    output_path = (
        args.output_path
        if args.output_path is not None
        else root / "frozen_metric_spec.json"
    )

    candidate_spec = load_json(candidate_dir / "metric_candidate_specifications.json")

    geometry_summary = load_json(root / "support_geometry_summary.json")

    support_ranking = load_csv(comparison_dir / "rankings_primary_support_only.csv")

    overall_ranking = load_csv(comparison_dir / "rankings_primary_overall.csv")

    random_fourier_ranking = load_csv(comparison_dir / "rankings_random_fourier.csv")

    feature_sets = candidate_spec.get(
        "feature_sets",
        {},
    )

    if "reduced" not in feature_sets:
        raise ValueError("Candidate specification is missing the reduced feature set.")

    reduced = feature_sets["reduced"]

    feature_columns = tuple(
        reduced.get(
            "feature_columns",
            (),
        )
    )

    if feature_columns != PRIMARY_FEATURE_COLUMNS:
        raise ValueError("Reduced feature columns do not match the selected metric.")

    geometry = reduced.get("geometry")

    if not isinstance(geometry, dict):
        raise ValueError("Reduced common geometry metadata is missing.")

    geometry_columns = tuple(
        geometry.get(
            "feature_columns",
            (),
        )
    )

    if geometry_columns != PRIMARY_FEATURE_COLUMNS:
        raise ValueError("Reduced geometry active columns are inconsistent.")

    geometry_mean = np.asarray(
        geometry.get("mean", ()),
        dtype=np.float64,
    )

    geometry_scale = np.asarray(
        geometry.get("scale", ()),
        dtype=np.float64,
    )

    expected_shape = (len(PRIMARY_FEATURE_COLUMNS),)

    if geometry_mean.shape != expected_shape:
        raise ValueError("Reduced geometry mean has the wrong shape.")

    if geometry_scale.shape != expected_shape or np.any(geometry_scale <= 0.0):
        raise ValueError("Reduced geometry scale is invalid.")

    k_neighbors = int(
        candidate_spec.get(
            "k_neighbors",
            -1,
        )
    )

    if k_neighbors != 5:
        raise ValueError("The selected primary metric must use five neighbors.")

    selected_evidence = unique_record(
        support_ranking,
        candidate_key=PRIMARY_CANDIDATE_KEY,
        table_name="support ranking",
    )

    if int(selected_evidence.get("rank", -1)) != 1:
        raise ValueError(
            "The selected metric is not ranked first " "among support-aware candidates."
        )

    secondary_evidence: list[dict[str, Any]] = []

    for candidate_key in SECONDARY_CANDIDATE_KEYS:
        ranking = (
            random_fourier_ranking
            if candidate_key == "spectral__family__raw_knn_mean"
            else overall_ranking
        )

        secondary_evidence.append(
            unique_record(
                ranking,
                candidate_key=candidate_key,
                table_name="secondary ranking",
            )
        )

    family_models = reduced.get(
        "family_support_models",
        {},
    )

    inventory: dict[
        str,
        dict[str, dict[str, Any]],
    ] = {}

    for support_name, models in family_models.items():
        inventory[str(support_name)] = {}

        for family, model in models.items():
            inventory[str(support_name)][str(family)] = {
                "name": str(model["name"]),
                "n_reference": int(model["n_reference"]),
                "nearest_radius": float(model["nearest_radius"]),
                "knn_mean_radius": float(model["knn_mean_radius"]),
            }

    specification = {
        "schema_version": 1,
        "status": "frozen",
        "selection_context": "support_metric_selection",
        "development_commit": DEVELOPMENT_COMMIT,
        "primary_metric": {
            "candidate_key": PRIMARY_CANDIDATE_KEY,
            "feature_set": "reduced",
            "feature_columns": list(PRIMARY_FEATURE_COLUMNS),
            "high_frequency_cutoff": int(geometry_summary["high_frequency_cutoff"]),
            "conditioning": ("same_initial_condition_family"),
            "distance": ("mean_euclidean_distance_to_" "k_nearest_training_states"),
            "k_neighbors": k_neighbors,
            "reported_quantity": ("raw_common_geometry_distance"),
            "normalization": "none",
            "reference_cloud": (
                "the evaluated model's own training split, "
                "restricted to the query IC family"
            ),
            "geometry": {
                "name": str(geometry["name"]),
                "fit_reference": (
                    "pooled original and exploratory-wide "
                    "Allen--Cahn training splits used during "
                    "metric development"
                ),
                "n_fit_rows": int(geometry["n_fit_rows"]),
                "mean": geometry_mean.tolist(),
                "scale": geometry_scale.tolist(),
                "dropped_feature_columns": list(
                    geometry.get(
                        "dropped_feature_columns",
                        (),
                    )
                ),
                "refit_for_confirmatory_support_ladder": False,
            },
        },
        "selection_evidence": selected_evidence,
        "secondary_diagnostics": secondary_evidence,
        "development_reference_inventory": inventory,
        "confirmatory_protocol": {
            "geometry_is_immutable": True,
            "feature_definition_is_immutable": True,
            "neighbor_count_is_immutable": True,
            "family_conditioning_is_immutable": True,
            "training_reference_cloud_changes_with_model": True,
            "allowed_reference_clouds": (
                "the train split of each formal " "support-ladder dataset"
            ),
            "selection_data_must_not_be_reused_to_retune_metric": True,
        },
        "limitations": [
            (
                "Family conditioning uses known synthetic-generator "
                "labels and is a controlled-benchmark diagnostic, "
                "not a generic deployment novelty detector."
            ),
            (
                "The frozen common geometry must not be refitted "
                "on the formal support ladder or its test shells."
            ),
            (
                "The metric measures empirical coverage in a "
                "diagnostic feature space rather than topological "
                "support in the full discretized state space."
            ),
        ],
        "source_artifacts": {
            "metric_candidate_specifications": str(
                candidate_dir / "metric_candidate_specifications.json"
            ),
            "support_ranking": str(
                comparison_dir / "rankings_primary_support_only.csv"
            ),
            "overall_ranking": str(comparison_dir / "rankings_primary_overall.csv"),
            "random_fourier_ranking": str(
                comparison_dir / "rankings_random_fourier.csv"
            ),
        },
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            specification,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("Allen--Cahn support metric frozen")
    print("=" * 88)
    print(f"Primary candidate: {PRIMARY_CANDIDATE_KEY}")
    print(f"Feature count:     {len(PRIMARY_FEATURE_COLUMNS)}")
    print(f"Neighbors:         {k_neighbors}")
    print(f"Output:            {output_path}")


if __name__ == "__main__":
    main()
