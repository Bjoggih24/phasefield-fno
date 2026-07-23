"""F5: Cahn--Hilliard conservation and state-error trade-offs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from phaseops.plotting.report.labels import (
    CH_METHOD_LABELS,
    CH_METHODS,
    EVALUATION_LABELS,
    EVALUATIONS,
)
from phaseops.plotting.report.style import (
    COLORS,
    METHOD_COLORS,
    METHOD_MARKERS,
    PAGE_WIDTH_IN,
    panel_title,
    report_style,
)
from phaseops.plotting.report.types import FigureBuild, SeedComparison

DISPLAY_FLOOR = 1.0e-18


def display_mass_drift(values: np.ndarray) -> np.ndarray:
    """Floor zero/tiny values for log rendering without changing source data."""
    array = np.asarray(values, dtype=np.float64)
    if np.any(array < 0.0):
        raise ValueError("Mass drift cannot be negative.")
    return np.maximum(array, DISPLAY_FLOOR)


def build(inputs: SeedComparison) -> FigureBuild:
    """Build the selected 2-by-4 structural comparison."""
    with report_style():
        figure, axes = plt.subplots(
            2,
            4,
            figsize=(PAGE_WIDTH_IN, 4.15),
            sharex=True,
            sharey="row",
            constrained_layout=True,
        )
        for column, evaluation in enumerate(EVALUATIONS):
            frame = inputs.by_seed.loc[inputs.by_seed["eval_dataset"] == evaluation]
            for row, (metric, label) in enumerate(
                (
                    ("pred_mass_drift_mean", "mean absolute mass drift"),
                    ("model_final_relL2", r"terminal relative error $e_T$"),
                )
            ):
                axis = axes[row, column]
                for x_position, method in enumerate(CH_METHODS):
                    values = frame.loc[frame["method"] == method, metric].to_numpy(
                        dtype=float
                    )
                    rendered = display_mass_drift(values) if row == 0 else values
                    jitter = np.linspace(-0.08, 0.08, len(rendered))
                    seed_points = axis.scatter(
                        x_position + jitter,
                        rendered,
                        s=15,
                        color=METHOD_COLORS[method],
                        marker=METHOD_MARKERS[method],
                        alpha=0.68,
                        linewidths=0,
                    )
                    seed_points.set_gid(f"f5-{row}-{evaluation}-{method}-seed-points")
                    mean = float(np.mean(values))
                    mean_rendered = (
                        float(display_mass_drift(np.asarray([mean]))[0])
                        if row == 0
                        else mean
                    )
                    if row == 0:
                        mean_point = axis.scatter(
                            x_position,
                            mean_rendered,
                            marker="D",
                            s=18,
                            color=COLORS["ink"],
                            zorder=3,
                        )
                        mean_point.set_gid(f"f5-drift-{evaluation}-{method}-mean")
                    else:
                        errorbar = axis.errorbar(
                            x_position,
                            mean_rendered,
                            yerr=float(np.std(values, ddof=1)),
                            fmt="D",
                            markersize=3.3,
                            color=COLORS["ink"],
                            capsize=2,
                            linewidth=0.75,
                        )
                        errorbar.lines[0].set_gid(
                            f"f5-error-{evaluation}-{method}-mean-sd"
                        )
                axis.set_yscale("log")
                axis.grid(axis="y", color=COLORS["grid"], linewidth=0.45)
                if row == 0:
                    axis.set_title(
                        panel_title(
                            chr(97 + column),
                            EVALUATION_LABELS[evaluation],
                        ),
                        loc="left",
                    )
                if column == 0:
                    axis.set_ylabel(label)
                axis.set_xticks(
                    range(len(CH_METHODS)),
                    [CH_METHOD_LABELS[name] for name in CH_METHODS],
                    rotation=25,
                    ha="right",
                )
        low_baseline = inputs.by_seed.loc[
            (inputs.by_seed["method"] == "baseline")
            & (inputs.by_seed["eval_dataset"] == "ood_epsilon_low"),
            "model_final_relL2",
        ].mean()
        low_mean_free = inputs.by_seed.loc[
            (inputs.by_seed["method"] == "mean_free_residual")
            & (inputs.by_seed["eval_dataset"] == "ood_epsilon_low"),
            "model_final_relL2",
        ].mean()
        axes[1, 2].text(
            0.03,
            0.97,
            (f"Baseline: {low_baseline:.3g}\n" f"Mean-free: {low_mean_free:.3g}"),
            transform=axes[1, 2].transAxes,
            ha="left",
            va="top",
            fontsize=6.4,
            bbox={"facecolor": "white", "edgecolor": COLORS["grid"], "pad": 2.0},
        )
        figure.suptitle(
            "Cahn–Hilliard mean enforcement",
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return FigureBuild(
        figure_id="f5_cahn_hilliard",
        figure=figure,
        sources=inputs.source_paths,
        selectors={
            "methods": list(CH_METHODS),
            "evaluations": list(EVALUATIONS),
            "metrics": ["pred_mass_drift_mean", "model_final_relL2"],
        },
        aggregation=(
            "three seed points and arithmetic mean in both rows; bottom-row "
            "state error also shows sample SD"
        ),
        uncertainty=(
            "Drift panels show three trained-seed values and their arithmetic "
            "mean; state-error panels additionally show sample SD across the "
            "three trained models."
        ),
        scale=(
            f"log axes; display-only mass-drift floor at {DISPLAY_FLOOR:.0e} "
            "without source mutation"
        ),
        qualifications=(
            "Bottom-row whiskers are sample SD across three trained seeds, not "
            "confidence intervals; top-row black diamonds are arithmetic means.",
            "Floating-point-scale drift does not imply lower state error; "
            "low-epsilon mean-free error is worse than baseline.",
        ),
    )
