"""Print retrospective report checks from saved data, without fitting or writing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LEVEL = "support_level"
KEY = [LEVEL, "shell", "trajectory_index"]
DIST = "support_distance_knn_mean"
K95 = "spectral_k95"
REL = "model_relative_l2_final"
MSE = "model_mse_final"
ERRORS = {
    "final_error": REL,
    "time_mean_error": "model_relative_l2_mean",
    "max_over_time_error": "model_relative_l2_max",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def ladder_rows(base: Path, artifacts: Path) -> pd.DataFrame:
    """Pair the four conditions by shell and input before comparing their errors."""
    raw = pd.read_csv(base / "rollouts/support_ladder_rollouts_by_seed.csv")
    geo = pd.read_csv(base / "geometry/shell_support_distances.csv")
    seeds = [5101, 5102, 5103]
    shells = [f"a{i}" for i in range(5)]
    expected = pd.MultiIndex.from_product(
        [["s0", "s1", "s2", "s3"], shells, range(128), seeds],
        names=[*KEY, "model_seed"],
    )
    raw = raw.set_index(list(expected.names)).sort_index()
    require(raw.index.equals(expected), "Missing, duplicate or unexpected ladder rows")
    geo = geo.set_index(KEY).sort_index()
    require(geo.index.equals(expected.droplevel(-1).unique()), "Geometry keys differ")
    require(geo.trajectory_seed.nunique() == 640, "Unexpected trajectory reuse")
    require(geo.support_k_neighbors.eq(5).all(), "Expected five neighbors")
    require(geo.support_reference_size.eq(109).all(), "Expected 109 training fields")
    features = [DIST, K95, "epsilon", "hf_ratio", "gradient_l2", "max_abs", "mean"]
    joined = raw.join(geo[features].add_suffix("_geo"), validate="many_to_one")
    np.testing.assert_allclose(
        joined[features], joined[[f"{x}_geo" for x in features]], rtol=1e-10, atol=1e-12
    )

    # Evaluate the denominator floor before applying the unit-interval grid weight.
    for shell in shells:
        path = (
            artifacts / f"datasets/allen_cahn/support_ladder/shells/shell_{shell}.npz"
        )
        with np.load(path, allow_pickle=False) as data:
            field = data["trajectories"][:, -1]
            np.testing.assert_allclose(np.diff(data["x"]), 1 / field.shape[1])
            norm = np.linalg.norm(field, axis=1)
            require(norm.min() > 1e-12, "Relative error floor active")
            meta = geo.xs(shell, level="shell")
            np.testing.assert_array_equal(
                meta.trajectory_seed, np.tile(data["seeds"], 4)
            )
            np.testing.assert_allclose(
                meta.epsilon, np.tile(data["epsilons"], 4), rtol=1e-10, atol=1e-12
            )
            geo.loc[pd.IndexSlice[:, shell, :], "norm"] = np.tile(
                norm / np.sqrt(field.shape[1]), 4
            )
    a4 = geo.xs("a4", level="shell")[DIST].unstack(LEVEL)
    source_errors = {}
    for level in ("s2", "s3"):
        for seed in seeds:
            folder = artifacts / f"rollouts/support_ladder/allen_cahn/support_{level}"
            source = pd.read_csv(folder / f"seed{seed}/shell_a4/rollout_metrics.csv")
            source = source.set_index("trajectory_index").sort_index()
            subset = raw.loc[pd.IndexSlice[level, "a4", :, seed], :]
            require(source.index.equals(pd.RangeIndex(128)), "Incorrect A4 inputs")
            source_errors[level, seed] = source[REL]
            cols = [*ERRORS.values(), MSE, "epsilon", "reference_energy_initial"]
            np.testing.assert_allclose(
                source[cols], subset[cols], rtol=1e-9, atol=1e-13
            )

    for seed in seeds:
        higher = source_errors["s3", seed] > source_errors["s2", seed]
        print(seed, "A4 closer and higher terminal:", ((a4.s3 < a4.s2) & higher).sum())
    print(
        "S0 A0 distance range:",
        geo.loc[("s0", "a0"), DIST].agg(["min", "max"]).to_dict(),
    )
    raw["absolute"] = np.sqrt(raw[MSE])
    cols = [*ERRORS.values(), "absolute"]
    require(np.isfinite(raw[cols]).all().all(), "Nonfinite errors")
    ref = raw.join(geo["norm"], validate="many_to_one").norm
    np.testing.assert_allclose(raw.absolute, raw[REL] * ref, atol=1e-14, rtol=1e-12)
    rows = geo[[DIST, K95, "norm"]].join(raw.groupby(level=KEY)[cols].mean())
    print(
        "Model-input rows, seed averages, inputs:",
        len(raw),
        len(rows),
        geo.trajectory_seed.nunique(),
    )
    print("Smallest reference norm:", ref.min())
    print("Mean reference norms:", rows.norm.groupby(level="shell").mean().to_dict())
    return rows


def rank_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Correlate ranks within one condition. Within-shell ranks are pooled once."""
    summary = {}
    for level, group in rows.groupby(level=LEVEL):
        pooled = group.rank(method="average")
        within = group.groupby(level="shell").rank(method="average")
        summary[level] = {
            "relative": pooled[DIST].corr(pooled[REL]),
            "absolute": pooled[DIST].corr(pooled.absolute),
            "within_rel": within[DIST].corr(within[REL]),
            "within_abs": within[DIST].corr(within.absolute),
            "within_k95_rel": within[K95].corr(within[REL]),
        }
    return pd.DataFrame.from_dict(summary, orient="index")


def check_ladder(root: Path) -> None:
    folder = root / "results/support_geometry/allen_cahn"
    base = folder / "support_ladder"
    rows = ladder_rows(base, root / "artifacts")
    print(rank_summary(rows).to_string())
    a4 = rows.xs("a4", level="shell").unstack(LEVEL)
    closer = a4[DIST].s3 < a4[DIST].s2
    worse = a4[REL].s3 > a4[REL].s2
    for _, group in rows.groupby(level="shell"):
        relative = group[REL].unstack(LEVEL)
        absolute = group.absolute.unstack(LEVEL)
        np.testing.assert_array_equal(relative.rank(axis=1), absolute.rank(axis=1))
    print(
        "A4 closer, higher terminal, both:",
        closer.sum(),
        worse.sum(),
        (closer & worse).sum(),
    )
    print("S2 lowest of four:", a4[REL].idxmin(axis=1).eq("s2").sum())
    boot = pd.read_csv(base / "reliability/paired_support_bootstrap.csv")
    intervals = boot.query(
        "shell == 'a4' and previous_support == 's2' and current_support == 's3'"
    ).set_index("target")
    require(
        len(intervals) == 3 and intervals.index.is_unique,
        "Expected three paired intervals",
    )
    require(
        intervals.n_bootstrap.eq(5000).all()
        and intervals.confidence_level.eq(0.95).all(),
        "Unexpected bootstrap settings",
    )
    for target, column in ERRORS.items():
        ratio = a4[column].s3.mean() / a4[column].s2.mean()
        stored = intervals.loc[target]
        np.testing.assert_allclose(ratio, stored.mean_error_ratio, rtol=1e-10)
        print(
            target,
            ratio,
            stored.mean_error_ratio_ci_low,
            stored.mean_error_ratio_ci_high,
        )

    fits = pd.read_csv(
        base
        / "breakpoints/shell_adjusted/shell_adjusted_breakpoint_model_comparison.csv"
    )
    best = fits[["linear_bic", "continuous_bic", "threshold_bic"]].idxmin(axis=1)
    print("Lowest BIC:", best.value_counts().to_dict())
    print(
        fits.query("target == 'final_error'")[
            [LEVEL, "continuous_slope_before", "continuous_slope_after"]
        ].to_string(index=False)
    )
    selection = folder / "metric_selection"
    metric = json.loads((selection / "frozen_metric_spec.json").read_text())[
        "primary_metric"
    ]
    scores = pd.read_csv(selection / "comparison/predictive_cv_primary.csv")
    skill = 1 - (scores.cv_rmse_log10 / scores.baseline_rmse_log10) ** 2
    np.testing.assert_allclose(
        skill, scores.cv_r2_against_baseline, atol=1e-14, rtol=1e-12
    )
    keys = [metric["candidate_key"], "direct_spectral_k95__direct_feature"]
    print(
        "Development skill:",
        skill.groupby(scores.candidate_key).mean().loc[keys].to_dict(),
    )


def check_coverage(root: Path) -> None:
    base = root / "results/ablations/allen_cahn/training_support/diagnostics"
    data = pd.read_csv(
        base / "ood_initial_conditions_by_ic_kind/ic_diagnostics_by_trajectory.csv"
    )
    methods = ["baseline_original_512", "same_ic_1024", "wide_ic_512"]
    data = data.loc[data.method.isin(methods)].copy()
    keys = ["method", "trajectory_index"]
    require(
        len(data) == 576
        and not data.duplicated([*keys, "seed"]).any()
        and data.groupby(keys).seed.nunique().eq(3).all()
        and data.groupby("method").seed.nunique().eq(3).all(),
        "AC keys",
    )
    counts = data.groupby("trajectory_index")[["epsilon", "ic_kind"]].nunique()
    require(len(counts) == 64 and counts.eq(1).all().all(), "Unpaired AC inputs")
    data["absolute"] = np.sqrt(data[MSE])
    means = data.groupby("method")[[REL, "absolute"]].mean().loc[methods]
    print(
        "AC all inputs",
        means,
        "Percent reductions",
        100 * (1 - means / means.iloc[0]),
        sep="\n",
    )
    rf = data.query("ic_kind == 'random_fourier'")
    require(rf.trajectory_index.nunique() == 27 and len(rf) == 243, "Fourier count")
    print("Fourier means:", rf.groupby("method")[REL].mean().loc[methods].to_dict())
    original = data[(data.method == methods[0]) & (data.seed == 5101)].set_index(
        "trajectory_index"
    )
    print("Largest relative error at", original[REL].idxmax())
    print(
        original.assign(norm=original.absolute / original[REL]).loc[
            [1, 25], [REL, "absolute", "norm"]
        ]
    )


def check_conservation(root: Path) -> None:
    table = pd.read_csv(
        root / "results/tables/report/appendix_cahn_hilliard_structure.csv"
    )
    methods = [f"mass_penalty_l{w}" for w in (1, 10, 100)]
    for metric in ("terminal_error_mean", "mass_drift_mean"):
        summary = table.pivot(index="eval_dataset", columns="method", values=metric)
        print(
            metric,
            summary[["baseline", *methods, "mass_projection"]].to_string(),
            sep="\n",
        )
    folders = {
        "baseline": "seed_sensitivity",
        "mass_projection": "ablations/mass_projection",
        "mean_free_residual": "ablations/mean_free_residual",
    }
    reference = None
    paired = {}
    for method, folder in folders.items():
        base = root / "artifacts/rollouts" / folder / "cahn_hilliard"
        models = {}
        for seed in (6102, 6103, 6104):
            records = pd.read_csv(
                base / f"seed{seed}/ood_epsilon_low/rollout_metrics.csv"
            )
            records = records.set_index("trajectory_index").sort_index()
            require(records.index.equals(pd.RangeIndex(64)), "CH keys")
            signature = records[
                ["epsilon", "reference_energy_initial", "reference_mass_final"]
            ]
            if reference is None:
                reference = signature
            np.testing.assert_allclose(signature, reference, rtol=1e-10, atol=1e-14)
            models[seed] = records[REL]
        paired[method] = pd.DataFrame(models)
        stored = table.loc[
            (table.method == method) & (table.eval_dataset == "ood_epsilon_low"),
            "terminal_error_mean",
        ].item()
        np.testing.assert_allclose(paired[method].to_numpy().mean(), stored, rtol=1e-10)
        print(method, "low epsilon", stored, paired[method].mean().to_dict())
    model = paired["mean_free_residual"]
    baseline = paired["baseline"]
    print(
        "Higher mean-free error by input and by seed:",
        (model.mean(axis=1) > baseline.mean(axis=1)).sum(),
        (model.mean() > baseline.mean()).sum(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    root = parser.parse_args().root
    with pd.option_context("display.precision", 9):
        check_ladder(root)
        check_coverage(root)
        check_conservation(root)


if __name__ == "__main__":
    main()
