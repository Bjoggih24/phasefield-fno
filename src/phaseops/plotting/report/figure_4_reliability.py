"""F4: frozen support distance and shell-adjusted reliability evidence."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from phaseops.plotting.report.labels import (
    BREAKPOINT_EVIDENCE_LABELS,
    SHELL_LABELS,
    SHELLS,
    SUPPORT_LABELS,
    SUPPORT_LEVELS,
)
from phaseops.plotting.report.sources import (
    evaluate_shell_adjusted_continuous,
    evaluate_shell_adjusted_linear,
    select_unique,
)
from phaseops.plotting.report.style import (
    COLORS,
    PAGE_WIDTH_IN,
    SHELL_COLORS,
    SHELL_MARKERS,
    panel_title,
    report_style,
)
from phaseops.plotting.report.types import FigureBuild, ReliabilityInputs


def build(inputs: ReliabilityInputs, *, variant: str = "selected") -> FigureBuild:
    """Build reliability panels from frozen selected relations."""
    if variant not in {"selected", "evidence_strip"}:
        raise ValueError("F4 variant must be 'selected' or 'evidence_strip'.")
    review_strip = variant == "evidence_strip"
    with report_style():
        figure, axes = plt.subplots(
            1,
            4,
            figsize=(PAGE_WIDTH_IN, 3.0 if review_strip else 2.65),
            sharex=True,
            sharey=True,
        )
        figure.subplots_adjust(
            left=0.10,
            right=0.985,
            bottom=0.30 if review_strip else 0.22,
            top=0.73,
            wspace=0.12,
        )
        for panel, (axis, support) in enumerate(zip(axes, SUPPORT_LEVELS, strict=True)):
            frame = inputs.trajectories.loc[
                inputs.trajectories["support_level"] == support
            ]
            fit = select_unique(
                inputs.synthesis,
                {"support_level": support},
                source="F4 breakpoint synthesis",
            )
            for shell in SHELLS:
                shell_frame = frame.loc[frame["shell"] == shell]
                axis.scatter(
                    shell_frame["support_distance_knn_mean"],
                    shell_frame["model_relative_l2_final_seed_mean"],
                    s=6,
                    alpha=0.42,
                    color=SHELL_COLORS[shell],
                    marker=SHELL_MARKERS[shell],
                    linewidths=0,
                    rasterized=True,
                    gid=f"f4-{support}-points-{shell}",
                )
            low = float(frame["support_distance_knn_mean"].min())
            high = float(frame["support_distance_knn_mean"].max())
            distance = np.geomspace(max(low, 1.0e-10), high, 180)
            reportable = bool(fit["breakpoint_reportable"])
            if reportable:
                for shell in SHELLS:
                    (line,) = axis.plot(
                        distance,
                        evaluate_shell_adjusted_continuous(fit, distance, shell),
                        color=SHELL_COLORS[shell],
                        linewidth=1.05,
                    )
                    line.set_gid(f"f4-{support}-segmented-{shell}")
                breakpoint_band = axis.axvspan(
                    float(fit["breakpoint_distance_ci_low"]),
                    float(fit["breakpoint_distance_ci_high"]),
                    color=COLORS["muted"],
                    alpha=0.13,
                    linewidth=0,
                )
                breakpoint_band.set_gid(f"f4-{support}-breakpoint-band")
                breakpoint_line = axis.axvline(
                    float(fit["continuous_breakpoint_distance"]),
                    color=COLORS["ink"],
                    linestyle="-" if support == "s0" else "--",
                    linewidth=0.8,
                )
                breakpoint_line.set_gid(f"f4-{support}-breakpoint")
            elif support == "s3":
                for shell in SHELLS:
                    (line,) = axis.plot(
                        distance,
                        evaluate_shell_adjusted_linear(fit, distance, shell),
                        color=SHELL_COLORS[shell],
                        linewidth=1.05,
                    )
                    line.set_gid(f"f4-{support}-linear-{shell}")
            evidence = BREAKPOINT_EVIDENCE_LABELS[str(fit["breakpoint_evidence_class"])]
            if variant == "selected":
                axis.text(
                    0.03,
                    0.97,
                    evidence,
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=6.4,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.86,
                        "pad": 1.0,
                    },
                )
            else:
                axis.text(
                    0.5,
                    -0.25,
                    evidence,
                    transform=axis.transAxes,
                    ha="center",
                    va="top",
                    fontsize=6.2,
                    linespacing=1.1,
                )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_title(
                panel_title(chr(97 + panel), SUPPORT_LABELS[support]),
                loc="left",
            )
            axis.grid(color=COLORS["grid"], linewidth=0.45)
        axes[0].set_ylabel(r"terminal relative error $e_T$")
        handles = [
            Line2D(
                [],
                [],
                linestyle="none",
                marker=SHELL_MARKERS[shell],
                markersize=4.2,
                markerfacecolor=SHELL_COLORS[shell],
                markeredgewidth=0,
                label=SHELL_LABELS[shell],
            )
            for shell in SHELLS
        ]
        legend = figure.legend(
            handles=handles,
            title="Evaluation shell",
            ncol=5,
            loc="upper right",
            bbox_to_anchor=(0.985, 0.965),
            frameon=True,
            fancybox=True,
            framealpha=0.96,
            edgecolor=COLORS["grid"],
            facecolor="white",
            borderpad=0.35,
            columnspacing=0.9,
            handlelength=0.8,
            handletextpad=0.25,
        )
        legend.get_title().set_fontsize(6.8)
        legend.get_frame().set_linewidth(0.6)
        figure.supxlabel(
            "Frozen same-family mean-5NN distance in standardized feature "
            r"space $d_s$",
            fontsize=8,
            y=0.04,
        )
        figure.suptitle(
            "Support distance and terminal rollout error",
            fontsize=10,
            x=0.01,
            y=0.96,
            ha="left",
        )
    return FigureBuild(
        figure_id="f4_reliability",
        figure=figure,
        sources=inputs.source_paths,
        selectors={
            "target": "final_error",
            "distance": "support_distance_knn_mean",
            "selected_relations": {
                "s0": "continuous_segmented",
                "s1": "continuous_segmented",
                "s2": "raw_points_only",
                "s3": "linear",
            },
            "evidence_classes": {
                str(row.support_level): str(row.breakpoint_evidence_class)
                for row in inputs.synthesis.itertuples()
            },
        },
        aggregation="raw trajectory points after averaging three model seeds",
        uncertainty="95% shell-stratified bootstrap interval for breakpoint location",
        scale=(
            "log-log panels; stored segmented relations for S0/S1, raw points "
            "only for S2, and the stored selected linear relation for S3"
        ),
        variant=variant,
        qualifications=(
            "Breakpoint intervals are shell-stratified trajectory-bootstrap "
            "intervals conditional on three fixed trained models.",
            "S2 receives no fitted relation; S3 receives its frozen selected "
            "shell-adjusted linear relation and no breakpoint line.",
            "Frozen evidence classes: S0=strong_flattening_knee, "
            "S1=qualified_flattening_knee, S2=unstable_steepening_tail, "
            "S3=linear_preferred.",
        ),
    )
