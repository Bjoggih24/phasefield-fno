"""Tests for rollout comparison analysis utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from phaseops.analysis.rollout_comparison import (
    RolloutMethod,
    aggregate_comparison,
    build_comparison_by_seed,
    compute_delta_vs_reference,
    make_report_markdown_table,
    parse_method_spec,
)


def _write_summary(
    root: Path,
    *,
    seed: int,
    eval_dataset: str,
    final_rel_l2: float,
    persistence_rel_l2: float,
    mass_drift: float,
) -> None:
    path = root / f"seed{seed}" / eval_dataset / "rollout_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "split": "test",
        "n_evaluated": 2,
        "checkpoint_epoch": 10,
        "mass_projection": False,
        "model_relative_l2_final_mean": final_rel_l2,
        "persistence_relative_l2_final_mean": persistence_rel_l2,
        "model_relative_l2_mean_mean": final_rel_l2 / 2.0,
        "model_relative_l2_max_mean": final_rel_l2,
        "model_relative_l2_final_max": final_rel_l2 * 2.0,
        "model_relative_l2_max_max": final_rel_l2 * 2.0,
        "prediction_max_energy_increase_mean": 0.0,
        "prediction_max_energy_increase_max": 0.0,
        "prediction_max_abs_mass_drift_mean": mass_drift,
        "prediction_max_abs_mass_drift_max": mass_drift * 2.0,
    }

    path.write_text(json.dumps(summary), encoding="utf-8")


def test_parse_method_spec() -> None:
    method = parse_method_spec("baseline=results/example")

    assert method.name == "baseline"
    assert method.root == Path("results/example")


def test_rollout_comparison_tables(tmp_path) -> None:
    baseline_root = tmp_path / "baseline"
    projected_root = tmp_path / "mass_projection"

    for seed in [1, 2]:
        _write_summary(
            baseline_root,
            seed=seed,
            eval_dataset="id",
            final_rel_l2=0.01 * seed,
            persistence_rel_l2=0.1,
            mass_drift=1e-4,
        )
        _write_summary(
            projected_root,
            seed=seed,
            eval_dataset="id",
            final_rel_l2=0.005 * seed,
            persistence_rel_l2=0.1,
            mass_drift=1e-16,
        )

    by_seed = build_comparison_by_seed(
        methods=[
            RolloutMethod(name="baseline", root=baseline_root),
            RolloutMethod(name="mass_projection", root=projected_root),
        ],
        equation="cahn_hilliard",
    )

    assert len(by_seed) == 4
    assert set(by_seed["method"]) == {"baseline", "mass_projection"}
    assert set(by_seed["seed"]) == {1, 2}
    assert "model_over_persistence" in by_seed.columns

    aggregate = aggregate_comparison(by_seed)

    assert isinstance(aggregate, pd.DataFrame)
    assert "model_final_relL2_mean" in aggregate.columns
    assert "pred_mass_drift_mean_mean" in aggregate.columns

    delta = compute_delta_vs_reference(
        aggregate,
        reference_method="baseline",
    )

    assert len(delta) == 1
    assert delta.loc[0, "method"] == "mass_projection"
    assert (
        delta.loc[0, "method_model_final_relL2"]
        < delta.loc[
            0,
            "reference_model_final_relL2",
        ]
    )
    assert delta.loc[0, "pred_mass_drift_reduction_factor"] > 1e10

    markdown = make_report_markdown_table(aggregate)

    assert "| Evaluation set | Method |" in markdown
    assert "mass_projection" in markdown
