"""Deterministic report-facing table builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.plotting.report.labels import EVALUATIONS
from phaseops.plotting.report.manifest import (
    MANIFEST_SCHEMA_VERSION,
    git_commit,
    sha256,
)
from phaseops.plotting.report.sources import ReportPaths, require_columns

AC_INTERVENTION_SOURCES = {
    "A3_gradient_loss": (
        "gradient_loss/gradient_sweep_0p1_1_10",
        "spatial-gradient matching",
        ("gradient_",),
    ),
    "A4_pde_residual": (
        "pde_residual/pde_weight_sweep_1e-8_1e-7_1e-6",
        "finite-weight PDE residual",
        ("pde_",),
    ),
    "A5_short_rollout": (
        "short_rollout/short_rollout_k3_k5",
        "autoregressive accumulation",
        ("short_rollout_",),
    ),
    "A6_combined": (
        "combined_methods/primary_combination_candidates",
        "coverage plus local/rollout objectives",
        ("original_k3_", "wide_ic_k3"),
    ),
}
BASELINE_METHODS = {"baseline", "baseline_original_512"}
INTERVENTION_CONCLUSIONS = {
    "A3_gradient_loss": (
        "Improves selected parameter shifts but leaves OOD-IC essentially unchanged."
    ),
    "A4_pde_residual": (
        "Improves the best low-epsilon cell but not the central IC-support failure."
    ),
    "A5_short_rollout": (
        "Reduces near/parameter-shift accumulation without repairing absent "
        "IC coverage."
    ),
    "A6_combined": (
        "Coverage supplies the dominant OOD-IC gain; local objectives refine "
        "represented regimes."
    ),
}
EVALUATION_PREFIXES = {
    "id": "id",
    "ood_epsilon_high": "epsilon_high",
    "ood_epsilon_low": "epsilon_low",
    "ood_initial_conditions": "ood_ic",
}


def _write_csv(path: Path, table: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return path


def build_t1(paths: ReportPaths) -> tuple[pd.DataFrame, tuple[Path, ...]]:
    """Build the one-step test comparison for both equations."""
    rows: list[dict[str, Any]] = []
    sources: list[Path] = []
    for equation in ("allen_cahn", "cahn_hilliard"):
        directory = paths.root / "results/baselines/one_step" / equation
        persistence_path = directory / "persistence.csv"
        direct_path = directory / "direct_fno_best.csv"
        residual_path = directory / "residual_fno_best.csv"
        sources.extend((persistence_path, direct_path, residual_path))
        persistence = pd.read_csv(persistence_path)
        direct = pd.read_csv(direct_path)
        residual = pd.read_csv(residual_path)
        persistence_row = persistence.loc[
            (persistence["split"] == "test")
            & (persistence["baseline"] == "persistence")
        ]
        direct_row = direct.loc[direct["split"] == "test"]
        residual_row = residual.loc[residual["split"] == "test"]
        if len(persistence_row) != 1 or len(direct_row) != 1 or len(residual_row) != 1:
            raise ValueError(f"T1 requires unique test rows for {equation}.")
        rows.append(
            {
                "equation": equation,
                "metric": "test mean per-sample relative L2",
                "persistence": float(persistence_row.iloc[0]["mean_relative_l2"]),
                "direct_fno_best": float(direct_row.iloc[0]["mean_relative_l2"]),
                "direct_best_epoch": int(direct_row.iloc[0]["checkpoint_epoch"]),
                "residual_fno_best": float(residual_row.iloc[0]["mean_relative_l2"]),
                "residual_best_epoch": int(residual_row.iloc[0]["checkpoint_epoch"]),
            }
        )
    return pd.DataFrame(rows), tuple(sources)


def build_ac_interventions(
    paths: ReportPaths,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[Path, ...]]:
    """Build compact best-cell and complete A3--A6 Allen--Cahn tables."""
    root = paths.root / "results/ablations/allen_cahn"
    compact: list[dict[str, Any]] = []
    complete: list[pd.DataFrame] = []
    sources: list[Path] = []
    for intervention, (
        relative,
        mechanism,
        candidate_prefixes,
    ) in AC_INTERVENTION_SOURCES.items():
        directory = root / relative
        seed_path = directory / "comparison_by_seed.csv"
        summary_path = directory / "comparison_mean_std.csv"
        sources.extend((seed_path, summary_path))
        by_seed = pd.read_csv(seed_path)
        summary = pd.read_csv(summary_path)
        require_columns(
            by_seed,
            ["method", "seed", "eval_dataset", "model_final_relL2"],
        )
        require_columns(
            summary,
            [
                "method",
                "eval_dataset",
                "model_final_relL2_mean",
                "model_final_relL2_std",
            ],
        )
        full = by_seed.copy()
        full.insert(0, "intervention", intervention)
        full.insert(1, "targeted_mechanism", mechanism)
        complete.append(full)
        for evaluation in EVALUATIONS:
            evaluation_rows = summary.loc[summary["eval_dataset"] == evaluation]
            baseline_rows = evaluation_rows.loc[
                evaluation_rows["method"].isin(BASELINE_METHODS)
            ]
            candidates = evaluation_rows.loc[
                evaluation_rows["method"].astype(str).str.startswith(candidate_prefixes)
            ]
            if len(baseline_rows) != 1 or candidates.empty:
                raise ValueError(
                    f"{intervention}/{evaluation} lacks a unique baseline "
                    "or candidates."
                )
            best = candidates.loc[candidates["model_final_relL2_mean"].idxmin()]
            baseline = float(baseline_rows.iloc[0]["model_final_relL2_mean"])
            mean = float(best["model_final_relL2_mean"])
            compact.append(
                {
                    "intervention": intervention,
                    "targeted_mechanism": mechanism,
                    "evaluation": evaluation,
                    "best_tested_configuration": str(best["method"]),
                    "terminal_error_mean": mean,
                    "terminal_error_sd": float(best["model_final_relL2_std"]),
                    "baseline_mean": baseline,
                    "percent_change_vs_baseline": 100.0 * (mean - baseline) / baseline,
                    "selection_scope": "best observed cell in the finite tested grid",
                }
            )
    compact_long = pd.DataFrame(compact)
    compact_rows: list[dict[str, Any]] = []
    for intervention in AC_INTERVENTION_SOURCES:
        selected = compact_long.loc[compact_long["intervention"] == intervention]
        row: dict[str, Any] = {
            "intervention": intervention,
            "targeted_mechanism": selected.iloc[0]["targeted_mechanism"],
            "conclusion": INTERVENTION_CONCLUSIONS[intervention],
            "selection_scope": "best observed cell per evaluation in the finite grid",
        }
        for evaluation, prefix in EVALUATION_PREFIXES.items():
            value = selected.loc[selected["evaluation"] == evaluation]
            if len(value) != 1:
                raise ValueError(
                    f"Missing compact intervention cell: {intervention}/{evaluation}."
                )
            item = value.iloc[0]
            row[f"{prefix}_best_configuration"] = item["best_tested_configuration"]
            row[f"{prefix}_terminal_error_mean"] = item["terminal_error_mean"]
            row[f"{prefix}_terminal_error_sd"] = item["terminal_error_sd"]
            row[f"{prefix}_percent_change_vs_baseline"] = item[
                "percent_change_vs_baseline"
            ]
        compact_rows.append(row)
    compact_table = pd.DataFrame(compact_rows)
    full_table = pd.concat(complete, ignore_index=True)
    mean_columns = [
        column
        for column in compact_table.columns
        if column.endswith("_terminal_error_mean")
    ]
    if not np.all(np.isfinite(compact_table[mean_columns].to_numpy())):
        raise ValueError("Non-finite Allen--Cahn compact table values.")
    return compact_table, full_table, tuple(sources)


def build_ch_structure(
    paths: ReportPaths,
) -> tuple[pd.DataFrame, tuple[Path, ...]]:
    """Build the complete CH baseline/soft/hard/mean-free source table."""
    penalty_path = paths.root / (
        "results/ablations/cahn_hilliard/structure_preservation/"
        "mass_penalty/lambda_sweep_1_10_100/comparison_by_seed.csv"
    )
    mean_free_path = paths.ch_structure_dir / "comparison_by_seed.csv"
    penalty = pd.read_csv(penalty_path)
    mean_free = pd.read_csv(mean_free_path)
    mean_free_only = mean_free.loc[mean_free["method"] == "mean_free_residual"]
    table = pd.concat((penalty, mean_free_only), ignore_index=True)
    methods = {
        "baseline",
        "mass_penalty_l1",
        "mass_penalty_l10",
        "mass_penalty_l100",
        "mass_projection",
        "mean_free_residual",
    }
    if set(table["method"].astype(str)) != methods:
        raise ValueError(
            f"Unexpected complete Cahn--Hilliard method set: {set(table['method'])!r}."
        )
    grouped = (
        table.groupby(["method", "eval_dataset"], sort=True)
        .agg(
            n_seeds=("seed", "nunique"),
            terminal_error_mean=("model_final_relL2", "mean"),
            terminal_error_sd=("model_final_relL2", "std"),
            mass_drift_mean=("pred_mass_drift_mean", "mean"),
            mass_drift_sd=("pred_mass_drift_mean", "std"),
        )
        .reset_index()
    )
    if not (grouped["n_seeds"] == 3).all() or len(grouped) != 6 * 4:
        raise ValueError(
            "CH table requires three seeds for six methods and four evaluations."
        )
    grouped["counterexample_note"] = ""
    mask = (grouped["method"] == "mean_free_residual") & (
        grouped["eval_dataset"] == "ood_epsilon_low"
    )
    grouped.loc[mask, "counterexample_note"] = (
        "Floating-point-scale drift but higher state error than baseline."
    )
    return grouped, (penalty_path, mean_free_path)


def write_tables(paths: ReportPaths) -> tuple[Path, ...]:
    """Write every selected report table and a provenance manifest."""
    output_dir = paths.report_tables
    t1, t1_sources = build_t1(paths)
    compact, complete, ac_sources = build_ac_interventions(paths)
    ch, ch_sources = build_ch_structure(paths)
    outputs = (
        _write_csv(output_dir / "t1_one_step_baselines.csv", t1),
        _write_csv(
            output_dir / "appendix_allen_cahn_interventions.csv",
            compact,
        ),
        _write_csv(
            output_dir / "appendix_allen_cahn_interventions_full.csv",
            complete,
        ),
        _write_csv(output_dir / "appendix_cahn_hilliard_structure.csv", ch),
    )
    source_map = {
        "t1_one_step_baselines.csv": t1_sources,
        "appendix_allen_cahn_interventions.csv": ac_sources,
        "appendix_allen_cahn_interventions_full.csv": ac_sources,
        "appendix_cahn_hilliard_structure.csv": ch_sources,
    }
    code_sources = tuple(
        paths.root / relative
        for relative in (
            "src/phaseops/plotting/report/tables.py",
            "src/phaseops/plotting/report/sources.py",
            "src/phaseops/plotting/report/labels.py",
            "src/phaseops/plotting/report/manifest.py",
            "scripts/build_report_assets.py",
        )
    )
    build_head_commit = git_commit(paths.root)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "command": (
            ".venv/bin/python scripts/build_report_assets.py "
            "--asset all --variant selected"
        ),
        "build_head_commit": build_head_commit,
        "git_commit": build_head_commit,
        "tables": [
            {
                "code_sources": [
                    {
                        "path": source.relative_to(paths.root).as_posix(),
                        "sha256": sha256(source),
                    }
                    for source in sorted(code_sources)
                ],
                "output": path.relative_to(paths.root).as_posix(),
                "output_sha256": sha256(path),
                "sources": [
                    {
                        "path": source.relative_to(paths.root).as_posix(),
                        "sha256": sha256(source),
                    }
                    for source in sorted(source_map[path.name])
                ],
            }
            for path in sorted(outputs)
        ],
    }
    manifest_path = output_dir / "table_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return (*outputs, manifest_path)
