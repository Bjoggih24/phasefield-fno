"""Validation tests for the explicit report-rollout exporter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.export_report_rollout_arrays import _validate_physical_metrics


def _canonical_physical_row() -> pd.Series:
    return pd.Series(
        {
            "trajectory_index": 0,
            "reference_energy_initial": 3.0,
            "reference_energy_final": 1.0,
            "reference_max_energy_increase": 0.0,
            "prediction_energy_initial": 3.0,
            "prediction_energy_final": 1.5,
            "prediction_max_energy_increase": 0.0,
            "reference_mass_initial": 0.25,
            "reference_mass_final": 0.27,
            "reference_max_abs_mass_drift": 0.02,
            "prediction_mass_initial": 0.25,
            "prediction_mass_final": 0.22,
            "prediction_max_abs_mass_drift": 0.03,
        }
    )


def test_physical_diagnostics_are_validated_and_auditable() -> None:
    comparison = _validate_physical_metrics(
        _canonical_physical_row(),
        reference_energy=np.asarray([3.0, 2.0, 1.0]),
        prediction_energy=np.asarray([3.0, 2.25, 1.5]),
        reference_mass=np.asarray([0.25, 0.26, 0.27]),
        prediction_mass=np.asarray([0.25, 0.24, 0.22]),
    )
    assert len(comparison) == 12
    assert all(
        item["validation_category"] == "physical"
        and item["absolute_difference"] <= item["allowed_difference"]
        and item["rounded_6_significant_equal"]
        for item in comparison.values()
    )
    assert comparison["reference_max_energy_increase"]["computed"] == 0.0
    assert comparison["prediction_max_energy_increase"]["computed"] == 0.0


def test_physical_validation_rejects_out_of_tolerance_change() -> None:
    canonical = _canonical_physical_row()
    canonical["prediction_energy_final"] = 1.6
    with pytest.raises(ValueError, match="prediction_energy_final differs"):
        _validate_physical_metrics(
            canonical,
            reference_energy=np.asarray([3.0, 2.0, 1.0]),
            prediction_energy=np.asarray([3.0, 2.25, 1.5]),
            reference_mass=np.asarray([0.25, 0.26, 0.27]),
            prediction_mass=np.asarray([0.25, 0.24, 0.22]),
        )
