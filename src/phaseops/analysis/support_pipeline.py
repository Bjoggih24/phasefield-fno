"""Pipeline utilities for joining IC support geometry with rollout errors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from phaseops.analysis.support_geometry import (
    EmpiricalSupportModel,
    StandardizedFeatureGeometry,
    fit_empirical_support_model,
    score_feature_table_against_support,
)

SUPPORT_RESULT_COLUMNS: tuple[str, ...] = (
    "support_reference_size",
    "support_feature_count",
    "support_k_neighbors",
    "support_calibration_quantile",
    "support_distance_nn",
    "support_distance_knn_mean",
    "support_radius_nn",
    "support_radius_knn_mean",
    "support_score_nn",
    "support_score_knn_mean",
)

MATCHED_SUPPORT_COLUMNS: tuple[str, ...] = (
    "support_distance_nn",
    "support_distance_knn_mean",
    "support_score_nn",
    "support_score_knn_mean",
)

DEFAULT_ROLLOUT_METRIC_COLUMNS: tuple[str, ...] = (
    "model_relative_l2_final",
    "model_relative_l2_mean",
    "model_relative_l2_max",
    "model_mse_final",
    "persistence_relative_l2_final",
    "model_over_persistence_final",
    "prediction_max_energy_increase",
    "prediction_max_abs_mass_drift",
)


def _validate_unique_trajectory_keys(
    table: pd.DataFrame,
    *,
    table_name: str,
) -> None:
    """Require one row per evaluation dataset and trajectory index."""
    key_columns = ["eval_dataset", "trajectory_index"]

    missing = [column for column in key_columns if column not in table.columns]

    if missing:
        raise ValueError(f"{table_name} is missing key columns: " + ", ".join(missing))

    duplicated = table.duplicated(key_columns, keep=False)

    if duplicated.any():
        duplicate_rows = table.loc[duplicated, key_columns]
        raise ValueError(
            f"{table_name} contains duplicate trajectory keys:\n"
            f"{duplicate_rows.to_string(index=False)}"
        )


def _validated_family_labels(
    table: pd.DataFrame,
    *,
    family_column: str,
    table_name: str,
) -> pd.Series:
    """Return validated, normalized initial-condition family labels."""
    if family_column not in table.columns:
        raise ValueError(f"{table_name} is missing family column {family_column!r}.")

    if table.empty:
        raise ValueError(f"{table_name} must be non-empty.")

    raw_labels = table[family_column]

    if raw_labels.isna().any():
        raise ValueError(f"{table_name} contains missing values in {family_column!r}.")

    labels = raw_labels.astype(str).str.strip()

    if (labels == "").any():
        raise ValueError(f"{table_name} contains empty values in {family_column!r}.")

    return labels


def _validate_shared_family_geometry(
    family_support_models: Mapping[str, EmpiricalSupportModel],
) -> StandardizedFeatureGeometry:
    """Require all family-conditioned clouds to share one fitted geometry."""
    if not family_support_models:
        raise ValueError("At least one family-conditioned support model is required.")

    models = list(family_support_models.values())
    reference_geometry = models[0].geometry

    for model in models[1:]:
        geometry = model.geometry

        if geometry.feature_columns != reference_geometry.feature_columns:
            raise ValueError(
                "Family-conditioned support models must use the same "
                "feature columns."
            )

        if geometry.dropped_feature_columns != (
            reference_geometry.dropped_feature_columns
        ):
            raise ValueError(
                "Family-conditioned support models must use the same "
                "dropped feature columns."
            )

        if not np.allclose(
            geometry.mean,
            reference_geometry.mean,
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            raise ValueError(
                "Family-conditioned support models must share the same " "feature mean."
            )

        if not np.allclose(
            geometry.scale,
            reference_geometry.scale,
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            raise ValueError(
                "Family-conditioned support models must share the same "
                "feature scale."
            )

    return reference_geometry


def fit_family_conditioned_support_models(
    reference_table: pd.DataFrame,
    *,
    geometry: StandardizedFeatureGeometry,
    name_prefix: str,
    family_column: str = "ic_kind",
    calibration_quantile: float = 0.95,
    k_neighbors: int = 5,
) -> dict[str, EmpiricalSupportModel]:
    """Fit one empirical support cloud for each IC family.

    All family clouds are represented in the same supplied geometry. The
    geometry should normally be fitted on the pooled original and wide training
    data so that distances remain comparable across supports and families.
    """
    if not name_prefix:
        raise ValueError("name_prefix must be non-empty.")

    labels = _validated_family_labels(
        reference_table,
        family_column=family_column,
        table_name="family support reference table",
    )

    models: dict[str, EmpiricalSupportModel] = {}

    for family in sorted(labels.unique()):
        family_table = reference_table.loc[labels == family].copy()

        if len(family_table) <= k_neighbors:
            raise ValueError(
                f"Family {family!r} has only {len(family_table)} reference "
                f"rows, but k_neighbors={k_neighbors} requires at least "
                f"{k_neighbors + 1} rows for leave-one-out calibration."
            )

        models[family] = fit_empirical_support_model(
            family_table,
            geometry=geometry,
            name=f"{name_prefix}:{family}",
            calibration_quantile=calibration_quantile,
            k_neighbors=k_neighbors,
        )

    return models


def score_feature_table_against_family_support(
    query_table: pd.DataFrame,
    *,
    family_support_models: Mapping[str, EmpiricalSupportModel],
    family_column: str = "ic_kind",
) -> pd.DataFrame:
    """Score every query against the training cloud from its own IC family."""
    if not query_table.index.is_unique:
        raise ValueError(
            "Family-conditioned scoring requires a unique DataFrame index."
        )

    _validate_shared_family_geometry(family_support_models)

    labels = _validated_family_labels(
        query_table,
        family_column=family_column,
        table_name="family support query table",
    )

    query_families = set(labels.unique())
    available_families = set(family_support_models)

    missing_families = query_families - available_families

    if missing_families:
        raise ValueError(
            "No family-conditioned support model is available for: "
            + ", ".join(sorted(missing_families))
        )

    result = query_table.copy()

    result["support_conditioning"] = "family"
    result["support_reference_family"] = labels
    result["geometry_name"] = ""
    result["support_name"] = ""

    for column in SUPPORT_RESULT_COLUMNS:
        result[column] = np.nan

    for family in sorted(query_families):
        mask = labels == family

        scored = score_feature_table_against_support(
            query_table.loc[mask],
            support_model=family_support_models[family],
        )

        result.loc[mask, "geometry_name"] = scored["geometry_name"].to_numpy()

        result.loc[mask, "support_name"] = scored["support_name"].to_numpy()

        for column in SUPPORT_RESULT_COLUMNS:
            result.loc[mask, column] = scored[column].to_numpy()

    required_finite_columns = (
        "support_reference_size",
        "support_feature_count",
        "support_k_neighbors",
        "support_calibration_quantile",
        "support_distance_nn",
        "support_distance_knn_mean",
        "support_radius_nn",
        "support_radius_knn_mean",
    )

    required_values = result.loc[
        :,
        list(required_finite_columns),
    ].to_numpy(
        dtype=np.float64,
    )

    if not np.all(np.isfinite(required_values)):
        raise RuntimeError(
            "Family-conditioned support scoring produced "
            "non-finite distances or calibration metadata."
        )

    return result


def score_feature_table_across_supports(
    query_table: pd.DataFrame,
    *,
    support_models: Mapping[str, EmpiricalSupportModel],
) -> pd.DataFrame:
    """Score the same query ICs against several empirical support models.

    Each support model receives a prefix such as ``original_relative`` or
    ``wide_common``. This keeps all distances for one trajectory on one row.
    """
    if not support_models:
        raise ValueError("At least one support model is required.")

    _validate_unique_trajectory_keys(
        query_table,
        table_name="query feature table",
    )

    result = query_table.copy()

    for prefix, support_model in support_models.items():
        if not prefix:
            raise ValueError("Support-model prefixes must be non-empty.")

        scored = score_feature_table_against_support(
            query_table,
            support_model=support_model,
        )

        for column in SUPPORT_RESULT_COLUMNS:
            if column not in scored.columns:
                raise ValueError(
                    f"Support scoring did not produce required column {column!r}."
                )

            result[f"{prefix}__{column}"] = scored[column].to_numpy()

    return result


def join_rollout_metrics_with_support_scores(
    rollout_metrics: pd.DataFrame,
    support_scores: pd.DataFrame,
    *,
    method_training_support: Mapping[str, str],
    relative_prefix_by_support: Mapping[str, str],
    common_prefix_by_support: Mapping[str, str],
) -> pd.DataFrame:
    """Join per-trajectory rollout metrics with IC support scores.

    Every model method is assigned a training-support label. The function then
    creates matched relative-geometry and common-geometry score columns using
    the correct empirical cloud for that model.
    """
    if rollout_metrics.empty:
        raise ValueError("rollout_metrics must be non-empty.")

    if support_scores.empty:
        raise ValueError("support_scores must be non-empty.")

    _validate_unique_trajectory_keys(
        support_scores,
        table_name="support score table",
    )

    required_rollout_columns = {
        "method",
        "eval_dataset",
        "trajectory_index",
    }

    missing_rollout_columns = required_rollout_columns - set(rollout_metrics.columns)

    if missing_rollout_columns:
        raise ValueError(
            "Rollout metrics are missing required columns: "
            + ", ".join(sorted(missing_rollout_columns))
        )

    methods = set(rollout_metrics["method"].astype(str))
    unmapped_methods = methods - set(method_training_support)

    if unmapped_methods:
        raise ValueError(
            "Training support is not defined for methods: "
            + ", ".join(sorted(unmapped_methods))
        )

    result = rollout_metrics.copy()
    result["training_support"] = result["method"].map(method_training_support)

    support_labels = set(result["training_support"].astype(str))

    missing_relative = support_labels - set(relative_prefix_by_support)
    missing_common = support_labels - set(common_prefix_by_support)

    if missing_relative:
        raise ValueError(
            "Relative score prefixes are missing for supports: "
            + ", ".join(sorted(missing_relative))
        )

    if missing_common:
        raise ValueError(
            "Common score prefixes are missing for supports: "
            + ", ".join(sorted(missing_common))
        )

    join_keys = ["eval_dataset", "trajectory_index"]

    # Rollout metrics already contain epsilon, mobility, equation, and IC kind.
    # Keep those copies and attach only non-overlapping feature/score columns.
    overlapping_non_keys = (set(result.columns) & set(support_scores.columns)) - set(
        join_keys
    )

    support_payload_columns = join_keys + [
        column
        for column in support_scores.columns
        if column not in overlapping_non_keys and column not in join_keys
    ]

    merged = result.merge(
        support_scores[support_payload_columns],
        on=join_keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        missing_keys = merged.loc[unmatched, join_keys].drop_duplicates()
        raise ValueError(
            "Some rollout rows could not be matched to support scores:\n"
            f"{missing_keys.to_string(index=False)}"
        )

    merged = merged.drop(columns="_merge")

    for suffix in MATCHED_SUPPORT_COLUMNS:
        relative_output = f"matched_relative_{suffix}"
        common_output = f"matched_common_{suffix}"

        merged[relative_output] = np.nan
        merged[common_output] = np.nan

        for support_label in support_labels:
            mask = merged["training_support"] == support_label

            relative_prefix = relative_prefix_by_support[support_label]
            common_prefix = common_prefix_by_support[support_label]

            relative_column = f"{relative_prefix}__{suffix}"
            common_column = f"{common_prefix}__{suffix}"

            if relative_column not in merged.columns:
                raise ValueError(
                    f"Missing relative support column {relative_column!r}."
                )

            if common_column not in merged.columns:
                raise ValueError(f"Missing common support column {common_column!r}.")

            merged.loc[mask, relative_output] = merged.loc[
                mask,
                relative_column,
            ]

            merged.loc[mask, common_output] = merged.loc[
                mask,
                common_column,
            ]

    return merged


def aggregate_support_scores(
    support_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate support-score distributions by evaluation set and IC family."""
    if support_scores.empty:
        raise ValueError("support_scores must be non-empty.")

    group_columns = ["eval_dataset", "ic_kind"]

    missing = [
        column for column in group_columns if column not in support_scores.columns
    ]

    if missing:
        raise ValueError(
            "Support scores are missing grouping columns: " + ", ".join(missing)
        )

    score_columns = [
        column for column in support_scores.columns if "__support_score_" in column
    ]

    if not score_columns:
        raise ValueError("No support-score columns were found.")

    aggregate = (
        support_scores.groupby(group_columns, dropna=False)[score_columns]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )

    aggregate.columns = [
        (
            "_".join(str(part) for part in column if str(part))
            if isinstance(column, tuple)
            else column
        )
        for column in aggregate.columns
    ]

    return aggregate.sort_values(group_columns).reset_index(drop=True)


def aggregate_rollout_geometry_by_trajectory(
    joined: pd.DataFrame,
    *,
    metric_columns: Sequence[str] = DEFAULT_ROLLOUT_METRIC_COLUMNS,
    additional_group_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Aggregate model-seed results for each method and trajectory."""
    if joined.empty:
        raise ValueError("joined rollout geometry table must be non-empty.")

    base_group_columns = [
        "method",
        "equation",
        "eval_dataset",
        "training_support",
        "trajectory_index",
        "ic_kind",
    ]

    extra_group_columns = list(additional_group_columns)

    if len(set(extra_group_columns)) != len(extra_group_columns):
        raise ValueError("additional_group_columns must not contain duplicates.")

    missing_extra_columns = [
        column for column in extra_group_columns if column not in joined.columns
    ]

    if missing_extra_columns:
        raise ValueError(
            "Joined table is missing additional grouping columns: "
            + ", ".join(missing_extra_columns)
        )

    group_columns = base_group_columns + [
        column for column in extra_group_columns if column not in base_group_columns
    ]

    missing_group_columns = [
        column for column in group_columns if column not in joined.columns
    ]

    if missing_group_columns:
        raise ValueError(
            "Joined table is missing grouping columns: "
            + ", ".join(missing_group_columns)
        )

    available_metrics = [
        column for column in metric_columns if column in joined.columns
    ]

    if not available_metrics:
        raise ValueError("None of the requested rollout metrics were found.")

    grouped = joined.groupby(
        group_columns,
        dropna=False,
        sort=True,
    )

    metric_aggregate = (
        grouped[available_metrics]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )

    metric_aggregate.columns = [
        (
            "_".join(str(part) for part in column if str(part))
            if isinstance(column, tuple)
            else column
        )
        for column in metric_aggregate.columns
    ]

    static_columns = [
        column
        for column in joined.columns
        if (
            "__support_" in column
            or column.startswith("matched_")
            or column.startswith("ic_param_")
            or column in SUPPORT_RESULT_COLUMNS
            or column
            in {
                "dataset",
                "split",
                "epsilon",
                "mobility",
                "trajectory_seed",
                "high_frequency_cutoff",
                "hf_ratio",
                "hf_power",
                "gradient_l2",
                "total_variation",
                "spectral_centroid",
                "spectral_k95",
                "max_abs",
                "mean",
                "std",
                "total_spectral_power",
                "dominant_mode",
                "prediction_mode",
                "mass_projection",
                "geometry_name",
                "support_name",
                "support_conditioning",
                "support_reference_family",
            }
        )
        and column not in group_columns
        and column not in available_metrics
    ]

    if static_columns:
        static_values = grouped[static_columns].first().reset_index()

        metric_aggregate = metric_aggregate.merge(
            static_values,
            on=group_columns,
            how="left",
            validate="one_to_one",
        )

    if "seed" in joined.columns:
        seed_counts = (
            grouped["seed"].nunique(dropna=True).rename("n_model_seeds").reset_index()
        )

        metric_aggregate = metric_aggregate.merge(
            seed_counts,
            on=group_columns,
            how="left",
            validate="one_to_one",
        )

    return metric_aggregate.sort_values(group_columns).reset_index(drop=True)
