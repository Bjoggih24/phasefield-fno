"""F2: training-support interventions across four Allen--Cahn evaluations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from phaseops.plotting.report.labels import (
    AC_SUPPORT_LABELS,
    AC_SUPPORT_METHODS,
    EVALUATION_LABELS,
    EVALUATIONS,
)
from phaseops.plotting.report.sources import select_unique
from phaseops.plotting.report.style import (
    COLORS,
    METHOD_COLORS,
    METHOD_MARKERS,
    PAGE_WIDTH_IN,
    panel_title,
    report_style,
)
from phaseops.plotting.report.types import FigureBuild, SeedComparison


def derived_annotations(summary: object) -> dict[str, float]:
    """Compute the three approved annotations from the frozen summary."""
    table = summary
    baseline_ood = float(
        select_unique(
            table,
            {
                "method": "baseline_original_512",
                "eval_dataset": "ood_initial_conditions",
            },
            source="F2 summary",
        )["model_final_relL2_mean"]
    )
    same_ood = float(
        select_unique(
            table,
            {"method": "same_ic_1024", "eval_dataset": "ood_initial_conditions"},
            source="F2 summary",
        )["model_final_relL2_mean"]
    )
    wide_ood = float(
        select_unique(
            table,
            {"method": "wide_ic_512", "eval_dataset": "ood_initial_conditions"},
            source="F2 summary",
        )["model_final_relL2_mean"]
    )
    return {
        "same_ood_reduction_percent": 100.0 * (baseline_ood - same_ood) / baseline_ood,
        "wide_ood_reduction_percent": 100.0 * (baseline_ood - wide_ood) / baseline_ood,
        "wide_ood_improvement_factor": baseline_ood / wide_ood,
    }


def build(
    inputs: SeedComparison,
    *,
    variant: str = "selected",
) -> FigureBuild:
    """Build the selected F2 or its facet-specific-scale review variant."""
    if variant not in {"selected", "facet_scale"}:
        raise ValueError("F2 variant must be 'selected' or 'facet_scale'.")
    annotations = derived_annotations(inputs.mean_std)
    with report_style():
        figure, axes = plt.subplots(
            2,
            2,
            figsize=(PAGE_WIDTH_IN, 4.5),
            sharey=variant == "selected",
            constrained_layout=True,
        )
        for panel, (axis, evaluation) in enumerate(
            zip(axes.flat, EVALUATIONS, strict=True)
        ):
            frame = inputs.by_seed.loc[inputs.by_seed["eval_dataset"] == evaluation]
            summary = inputs.mean_std.loc[inputs.mean_std["eval_dataset"] == evaluation]
            for x_position, method in enumerate(AC_SUPPORT_METHODS):
                points = frame.loc[frame["method"] == method, "model_final_relL2"]
                row = select_unique(
                    summary,
                    {"method": method},
                    source=f"F2 {evaluation} summary",
                )
                jitter = np.linspace(-0.08, 0.08, len(points))
                axis.scatter(
                    x_position + jitter,
                    points,
                    s=20,
                    color=METHOD_COLORS[method],
                    marker=METHOD_MARKERS[method],
                    alpha=0.72,
                    linewidths=0,
                    zorder=2,
                )
                axis.errorbar(
                    x_position,
                    float(row["model_final_relL2_mean"]),
                    yerr=float(row["model_final_relL2_std"]),
                    fmt="D",
                    markersize=4,
                    color=COLORS["ink"],
                    capsize=2.5,
                    linewidth=0.9,
                    zorder=3,
                )
            axis.set_yscale("log")
            axis.set_xticks(
                range(len(AC_SUPPORT_METHODS)),
                [AC_SUPPORT_LABELS[name] for name in AC_SUPPORT_METHODS],
                rotation=20,
                ha="right",
            )
            axis.set_title(
                panel_title(chr(97 + panel), EVALUATION_LABELS[evaluation]),
                loc="left",
            )
            axis.grid(axis="y", color=COLORS["grid"], linewidth=0.5)
            if panel % 2 == 0:
                axis.set_ylabel(r"terminal relative error $e_T$")

        axes[1, 1].text(
            0.02,
            0.72,
            (
                "Same-support OOD-IC error reduction: "
                f"{annotations['same_ood_reduction_percent']:.2f}%\n"
                "Widened-support OOD-IC error reduction: "
                f"{annotations['wide_ood_reduction_percent']:.2f}%\n"
                "Original/widened error ratio: "
                f"{annotations['wide_ood_improvement_factor']:.2f}×"
            ),
            transform=axes[1, 1].transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "edgecolor": COLORS["grid"], "pad": 2.5},
        )
        seed_handle = Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=4.5,
            markerfacecolor=METHOD_COLORS["baseline_original_512"],
            markeredgewidth=0,
            label="colored marker: trained-model seed",
        )
        summary_handle = axes[0, 0].errorbar(
            [np.nan],
            [np.nan],
            yerr=[1.0],
            fmt="D",
            markersize=4,
            color=COLORS["ink"],
            capsize=2.5,
            linewidth=0.9,
            label="black diamond and whisker: mean ± SD, n=3",
        )
        figure.legend(
            handles=[seed_handle, summary_handle],
            loc="outside upper right",
            ncol=2,
            frameon=False,
            fontsize=5.8,
            handletextpad=0.35,
            columnspacing=0.9,
        )
        figure.suptitle(
            "Training-support intervention",
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return FigureBuild(
        figure_id="f2_support_intervention",
        figure=figure,
        sources=inputs.source_paths,
        selectors={
            "methods": list(AC_SUPPORT_METHODS),
            "evaluations": list(EVALUATIONS),
            "metric": "model_final_relL2",
        },
        aggregation="three seed points; stored arithmetic mean and sample SD",
        uncertainty="sample SD across three independently trained model seeds",
        scale=(
            "common log y-axis across facets"
            if variant == "selected"
            else "facet-specific log y-axes"
        ),
        variant=variant,
        qualifications=(
            "Whiskers are sample SD across three trained seeds, not "
            "confidence intervals.",
            "Best observed behavior is conditional on the finite tested "
            "support interventions.",
        ),
    )
