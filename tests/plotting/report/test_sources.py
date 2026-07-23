"""Strict source-loader tests for report assets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phaseops.plotting.report.figure_2_support_intervention import (
    derived_annotations,
)
from phaseops.plotting.report.labels import (
    EQUATION_LABELS,
    EVALUATIONS,
    IC_FAMILY_LABELS,
    SUPPORT_LEVELS,
    ordered,
)
from phaseops.plotting.report.sources import (
    ReportPaths,
    _require_finite,
    _validate_seed_groups,
    evaluate_shell_adjusted_linear,
    load_f2_inputs,
    load_f3_inputs,
    load_f4_inputs,
    load_f5_inputs,
    matrix_argmins,
    require_columns,
    select_unique,
)


def test_require_columns_sorts_set_diagnostics() -> None:
    table = pd.DataFrame({"present": [1]})
    with pytest.raises(
        ValueError,
        match=r"Missing required columns: alpha, middle, zeta$",
    ):
        require_columns(table, {"zeta", "alpha", "middle"})


def test_publication_labels_and_ordering_are_stable() -> None:
    assert EQUATION_LABELS["allen_cahn"] == "Allen–Cahn"
    assert IC_FAMILY_LABELS["random_fourier"] == "random Fourier"
    assert ordered(set(SUPPORT_LEVELS), SUPPORT_LEVELS, name="supports") == (
        "s0",
        "s1",
        "s2",
        "s3",
    )
    with pytest.raises(ValueError, match="unexpected"):
        ordered({"s0", "wrong"}, SUPPORT_LEVELS, name="supports")


def test_select_unique_rejects_missing_and_duplicate_rows() -> None:
    table = pd.DataFrame({"kind": ["a", "a"], "value": [1, 2]})
    with pytest.raises(ValueError, match="found 2"):
        select_unique(table, {"kind": "a"}, source="synthetic")
    with pytest.raises(ValueError, match="found 0"):
        select_unique(table, {"kind": "b"}, source="synthetic")


def test_finite_and_seed_group_validation_fail_clearly() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        _require_finite(pd.DataFrame({"value": [np.nan]}), ["value"])
    incomplete = pd.DataFrame(
        {
            "method": ["m0", "m0"],
            "eval_dataset": ["id", "id"],
            "seed": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="exactly three seeds"):
        _validate_seed_groups(
            incomplete,
            methods=("m0",),
            evaluations=("id",),
        )
    duplicate = pd.concat(
        [
            incomplete,
            pd.DataFrame(
                {
                    "method": ["m0", "m0"],
                    "eval_dataset": ["id", "id"],
                    "seed": [2, 3],
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        _validate_seed_groups(
            duplicate,
            methods=("m0",),
            evaluations=("id",),
        )


def test_report_output_paths_are_stable(tmp_path) -> None:
    paths = ReportPaths(tmp_path)
    assert paths.report_exports == tmp_path / (
        "artifacts/rollouts/report_exports/allen_cahn/" "ood_initial_conditions"
    )
    assert paths.report_figures == tmp_path / "results/figures/report"
    assert paths.report_tables == tmp_path / "results/tables/report"


def test_f2_seed_means_sd_and_annotations_match_frozen_summaries() -> None:
    inputs = load_f2_inputs(ReportPaths.discover())
    grouped = (
        inputs.by_seed.groupby(["method", "eval_dataset"], sort=True)[
            "model_final_relL2"
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    merged = inputs.mean_std.merge(
        grouped,
        on=["method", "eval_dataset"],
        validate="one_to_one",
    )
    np.testing.assert_allclose(merged["model_final_relL2_mean"], merged["mean"])
    np.testing.assert_allclose(merged["model_final_relL2_std"], merged["std"])
    annotations = derived_annotations(inputs.mean_std)
    assert annotations["same_ood_reduction_percent"] == pytest.approx(4.3987444)
    assert annotations["wide_ood_reduction_percent"] == pytest.approx(97.8377599)
    assert annotations["wide_ood_improvement_factor"] == pytest.approx(46.2483319)


def test_f3_shapes_orders_and_argmins_are_frozen() -> None:
    inputs = load_f3_inputs(ReportPaths.discover())
    for matrix in (inputs.final, inputs.time_mean, inputs.maximum):
        assert matrix.shape == (4, 5)
        assert np.all(np.isfinite(matrix))
        assert np.all(matrix.to_numpy() > 0.0)
    assert matrix_argmins(inputs) == {
        "final_error": {
            "a0": "s1",
            "a1": "s1",
            "a2": "s2",
            "a3": "s2",
            "a4": "s2",
        },
        "time_mean_error": {
            "a0": "s1",
            "a1": "s1",
            "a2": "s2",
            "a3": "s2",
            "a4": "s3",
        },
        "max_over_time_error": {
            "a0": "s1",
            "a1": "s1",
            "a2": "s2",
            "a3": "s2",
            "a4": "s3",
        },
    }


def test_f4_reportability_is_loaded_before_rendering() -> None:
    inputs = load_f4_inputs(ReportPaths.discover())
    final = inputs.synthesis.set_index("support_level")
    assert final["breakpoint_reportable"].to_dict() == {
        "s0": True,
        "s1": True,
        "s2": False,
        "s3": False,
    }
    counts = inputs.trajectories.groupby(["support_level", "shell"]).size()
    assert (counts == 128).all()
    s3 = final.loc["s3"]
    assert s3["primary_curve_shape"] == "linear"
    assert not bool(s3["breakpoint_reportable"])
    coefficients = s3[
        [
            "linear_intercept",
            "linear_log1p_distance",
            "linear_shell_a1_offset",
            "linear_shell_a2_offset",
            "linear_shell_a3_offset",
            "linear_shell_a4_offset",
        ]
    ].to_numpy(dtype=float)
    assert np.all(np.isfinite(coefficients))
    distance = np.asarray([0.5, 2.0, 8.0])
    expected = np.power(
        10.0,
        float(s3["linear_intercept"])
        + float(s3["linear_log1p_distance"]) * np.log1p(distance),
    )
    np.testing.assert_allclose(
        evaluate_shell_adjusted_linear(s3, distance, "a0"),
        expected,
    )


def test_f5_has_three_seeds_in_every_method_evaluation_cell() -> None:
    inputs = load_f5_inputs(ReportPaths.discover())
    counts = inputs.by_seed.groupby(["method", "eval_dataset"])["seed"].nunique()
    assert len(counts) == 4 * len(EVALUATIONS)
    assert (counts == 3).all()
