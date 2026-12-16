"""F3: fixed-budget support breadth redistributes error across shells."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from phaseops.plotting.report.labels import (
    SHELL_LABELS,
    SHELLS,
    SUPPORT_LABELS,
    SUPPORT_LEVELS,
    TARGET_LABELS,
)
from phaseops.plotting.report.sources import matrix_argmins
from phaseops.plotting.report.style import PAGE_WIDTH_IN, panel_title, report_style
from phaseops.plotting.report.types import FigureBuild, SupportMatrices


def _label_color(rgb: tuple[float, float, float]) -> str:
    """Choose the higher-contrast ink using linearized sRGB luminance."""
    channels = np.asarray(rgb)
    linear = np.where(
        channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4
    )
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    black = (luminance + 0.05) / 0.05
    white = 1.05 / (luminance + 0.05)
    return "black" if black >= white else "white"


def build(inputs: SupportMatrices, *, variant: str = "selected") -> FigureBuild:
    """Build the selected labelled heatmaps or reduced-text review variant."""
    if variant not in {"selected", "reduced_text"}:
        raise ValueError("F3 variant must be 'selected' or 'reduced_text'.")
    matrices = (
        ("final_error", inputs.final),
        ("time_mean_error", inputs.time_mean),
        ("max_over_time_error", inputs.maximum),
    )
    values = np.concatenate(
        [matrix.to_numpy(dtype=float).ravel() for _, matrix in matrices]
    )
    norm = LogNorm(vmin=float(values.min()), vmax=float(values.max()))
    best = matrix_argmins(inputs)
    with report_style():
        figure, axes = plt.subplots(
            1,
            3,
            figsize=(PAGE_WIDTH_IN, 2.96),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        image = None
        for panel, (axis, (target, matrix)) in enumerate(
            zip(axes, matrices, strict=True)
        ):
            image = axis.imshow(
                matrix.to_numpy(dtype=float),
                cmap="viridis",
                norm=norm,
                aspect="auto",
                interpolation="nearest",
            )
            axis.set_title(
                panel_title(chr(97 + panel), TARGET_LABELS[target]),
                loc="left",
            )
            axis.set_xticks(range(len(SHELLS)), [SHELL_LABELS[name] for name in SHELLS])
            axis.set_yticks(
                range(len(SUPPORT_LEVELS)),
                [SUPPORT_LABELS[name] for name in SUPPORT_LEVELS],
            )
            axis.set_xlabel("evaluation shell")
            if panel == 0:
                axis.set_ylabel("training support")
            else:
                axis.tick_params(axis="y", left=False)
            for column, shell in enumerate(SHELLS):
                row = SUPPORT_LEVELS.index(best[target][shell])
                axis.scatter(
                    column - 0.27,
                    row - 0.27,
                    marker="*",
                    s=36,
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.55,
                )
            if variant == "selected":
                for column in range(5):
                    errors = matrix.iloc[:, column].to_numpy(dtype=float)
                    labels = [f"{value:.2g}" for value in errors]
                    for row, value in enumerate(errors):
                        label = labels[row]
                        if labels.count(label) > 1:
                            label = f"{value:.3g}"
                        axis.text(
                            column,
                            row,
                            label,
                            ha="center",
                            va="center",
                            fontsize=6.4,
                            color=_label_color(image.to_rgba(value)[:3]),
                        )
        if image is None:
            raise RuntimeError("F3 did not render a heatmap.")
        figure.colorbar(
            image,
            ax=axes,
            label="relative error (common logarithmic scale)",
            location="bottom",
            fraction=0.06,
            pad=0.04,
        )
        figure.text(
            0.99,
            0.975,
            "★ lowest mean error within each shell and target",
            ha="right",
            va="top",
            fontsize=6.5,
        )
        figure.suptitle(
            "Matched-budget support ladder",
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return FigureBuild(
        figure_id="f3_support_ladder",
        figure=figure,
        sources=inputs.source_paths,
        selectors={
            "supports": list(SUPPORT_LEVELS),
            "shells": list(SHELLS),
            "targets": [name for name, _ in matrices],
            "dataset_trajectory_budget_per_support": 512,
            "trajectories_per_cell": 128,
            "trained_model_seeds": 3,
            "intervention": "random_fourier_support_only",
        },
        aggregation=(
            "for each trajectory, scalar rollout metrics are averaged across "
            "three model seeds; each cell then averages 128 trajectory metrics"
        ),
        uncertainty="not shown; each cell is a frozen mean",
        scale="one shared LogNorm across all three heatmaps",
        variant=variant,
        qualifications=(
            "No predicted fields are ensemble-averaged; each cell averages "
            "seed-mean scalar metrics over 128 trajectories, with no cell CI.",
            "Best support is target- and shell-specific; shell labels are "
            "not equal distance intervals.",
        ),
    )
