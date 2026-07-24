"""F1: a stable-looking Allen--Cahn rollout can still be wrong."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm

from phaseops.plotting.report.labels import IC_FAMILIES, IC_FAMILY_LABELS
from phaseops.plotting.report.style import (
    COLORS,
    ERROR_CMAP,
    PAGE_WIDTH_IN,
    panel_title,
    report_style,
)
from phaseops.plotting.report.types import F1Inputs, FigureBuild, RolloutBundle


def _heatmap(
    axis: plt.Axes,
    values: np.ndarray,
    *,
    x: np.ndarray,
    t: np.ndarray,
    title: str,
    cmap: str | object,
    norm: Normalize,
    title_fontsize: float | None = None,
) -> object:
    image = axis.pcolormesh(
        x,
        t,
        values,
        shading="auto",
        cmap=cmap,
        norm=norm,
        rasterized=True,
    )
    axis.set_title(title, loc="left", fontsize=title_fontsize)
    axis.set_xlabel(r"$x$")
    axis.set_ylabel(r"$t$")
    return image


def build(inputs: F1Inputs) -> FigureBuild:
    """Build the selected six-panel F1."""
    bundle = inputs.bundle
    arrays = bundle.arrays
    context = inputs.context
    feature = inputs.feature
    trajectory_index = int(arrays["trajectory_index"])

    reference = arrays["reference"]
    prediction = arrays["prediction"]
    absolute_error = arrays["absolute_error"]
    extent = max(abs(float(reference.min())), abs(float(reference.max())))
    extent = max(extent, abs(float(prediction.min())), abs(float(prediction.max())))
    state_norm = TwoSlopeNorm(vmin=-extent, vcenter=0.0, vmax=extent)
    error_norm = Normalize(vmin=0.0, vmax=float(absolute_error.max()))

    with report_style():
        figure = plt.figure(figsize=(PAGE_WIDTH_IN, 5.25), constrained_layout=True)
        grid = figure.add_gridspec(2, 3, height_ratios=(1.03, 0.9))
        axes = np.asarray(
            [
                figure.add_subplot(grid[0, 0]),
                figure.add_subplot(grid[0, 1]),
                figure.add_subplot(grid[0, 2]),
                figure.add_subplot(grid[1, 0]),
                figure.add_subplot(grid[1, 1]),
                figure.add_subplot(grid[1, 2]),
            ]
        )
        state_image = _heatmap(
            axes[0],
            reference,
            x=arrays["x"],
            t=arrays["t"],
            title=panel_title("a", "Reference"),
            cmap="RdBu_r",
            norm=state_norm,
        )
        _heatmap(
            axes[1],
            prediction,
            x=arrays["x"],
            t=arrays["t"],
            title=panel_title("b", "Prediction — Residual FNO"),
            cmap="RdBu_r",
            norm=state_norm,
        )
        error_image = _heatmap(
            axes[2],
            absolute_error,
            x=arrays["x"],
            t=arrays["t"],
            title=panel_title("c", "Absolute state error"),
            cmap=ERROR_CMAP,
            norm=error_norm,
        )
        figure.colorbar(
            state_image,
            ax=[axes[0], axes[1]],
            label=r"state $u$",
            fraction=0.035,
        )
        figure.colorbar(
            error_image,
            ax=axes[2],
            label=r"$|\widehat u-u|$",
            fraction=0.065,
        )

        axes[3].plot(arrays["t"], arrays["relative_l2"], color=COLORS["red"])
        axes[3].scatter(
            arrays["t"][-1],
            arrays["relative_l2"][-1],
            s=22,
            color=COLORS["red"],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        axes[3].set_yscale("log")
        axes[3].set_title(
            panel_title("d", "Relative state error"),
            loc="left",
            fontsize=8,
        )
        axes[3].set_xlabel(r"$t$")
        axes[3].set_ylabel("relative L2 error")
        axes[3].grid(axis="y", color=COLORS["grid"], linewidth=0.5)

        # Free-energy history. Direct line labels are cleaner than an
        # in-panel legend for this compact report figure.
        axes[4].plot(
            arrays["t"],
            arrays["reference_energy"],
            color=COLORS["ink"],
            linewidth=1.4,
        )
        axes[4].plot(
            arrays["t"],
            arrays["prediction_energy"],
            color=COLORS["orange"],
            linestyle="--",
            linewidth=1.4,
        )
        axes[4].set_title(
            panel_title("e", "Free-energy history"),
            loc="left",
            fontsize=8,
        )
        axes[4].set_xlabel(r"$t$")
        axes[4].set_ylabel(r"$E_\varepsilon[u]$")
        axes[4].grid(axis="y", color=COLORS["grid"], linewidth=0.5)

        # Label the curves directly at their final saved values. The negative
        # horizontal offset keeps both labels inside the right-hand boundary.
        direct_label_box = {
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.82,
            "pad": 0.5,
        }
        axes[4].annotate(
            "prediction",
            xy=(
                float(arrays["t"][-1]),
                float(arrays["prediction_energy"][-1]),
            ),
            xytext=(-5, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=6.4,
            color=COLORS["orange"],
            bbox=direct_label_box,
            zorder=4,
        )
        axes[4].annotate(
            "reference",
            xy=(
                float(arrays["t"][-1]),
                float(arrays["reference_energy"][-1]),
            ),
            xytext=(-5, 5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=6.4,
            color=COLORS["ink"],
            bbox=direct_label_box,
            zorder=4,
        )

        positive_increment = max(
            0.0,
            float(np.max(np.diff(arrays["prediction_energy"]))),
        )
        energy_note = (
            "no positive\nsaved-step\nincrement"
            if positive_increment == 0.0
            else ("max positive\nsaved-step\n" f"increment: {positive_increment:.1g}")
        )
        axes[4].text(
            0.4,
            0.4,
            energy_note,
            transform=axes[4].transAxes,
            ha="left",
            va="bottom",
            fontsize=5,
            linespacing=1.05,
            color=COLORS["red"],
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 0.7,
            },
            zorder=4,
        )

        kinds = list(IC_FAMILIES)
        y_positions = {kind: index for index, kind in enumerate(kinds)}
        for kind, frame in context.groupby("ic_kind", sort=True):
            y = np.full(len(frame), y_positions[str(kind)], dtype=float)
            jitter = np.linspace(-0.13, 0.13, len(frame))
            axes[5].scatter(
                frame["model_relative_l2_final"],
                y + jitter,
                s=10,
                color=COLORS["muted"],
                alpha=0.72,
                linewidths=0,
            )
        for index, color, marker in (
            (0, COLORS["blue"], "o"),
            (1, COLORS["red"], "*"),
        ):
            row = context.loc[context["trajectory_index"] == index].iloc[0]
            axes[5].scatter(
                row["model_relative_l2_final"],
                y_positions[str(row["ic_kind"])],
                s=30 if index == 0 else 45,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
                gid=f"f1-trajectory-{index}",
            )
            axes[5].annotate(
                str(index),
                (
                    float(row["model_relative_l2_final"]),
                    y_positions[str(row["ic_kind"])],
                ),
                xytext=(2, 6) if index == 1 else (-2, 6),
                textcoords="offset points",
                ha="left" if index == 1 else "right",
                fontsize=6.5,
                color=color,
            )
        worst = context.loc[context["model_relative_l2_final"].idxmax()]
        axes[5].scatter(
            worst["model_relative_l2_final"],
            y_positions[str(worst["ic_kind"])],
            s=20,
            marker="D",
            color=COLORS["blue"],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
            gid="f1-bundle-maximum",
        )
        axes[5].annotate(
            f"max {int(worst['trajectory_index'])}",
            (
                float(worst["model_relative_l2_final"]),
                y_positions[str(worst["ic_kind"])],
            ),
            xytext=(8.9, -9),
            textcoords="offset points",
            ha="right",
            fontsize=4.5,
            color=COLORS["blue"],
        )
        axes[5].set_xscale("log")
        axes[5].set_yticks(
            range(len(kinds)),
            [IC_FAMILY_LABELS[kind] for kind in kinds],
        )
        axes[5].set_xlabel(r"terminal relative error $e_T$")
        axes[5].set_title(
            panel_title("f", "OOD-IC bundle context"),
            loc="left",
            fontsize=8,
        )
        axes[5].grid(axis="x", color=COLORS["grid"], linewidth=0.5)
        figure.suptitle(
            f"Allen–Cahn OOD-IC rollout (trajectory {trajectory_index})",
            fontsize=10,
            x=0.01,
            ha="left",
        )

    return FigureBuild(
        figure_id="f1_stable_wrong",
        figure=figure,
        sources=inputs.source_paths,
        selectors={
            "equation": "allen_cahn",
            "evaluation": "ood_initial_conditions",
            "ic_family": str(feature["ic_kind"]),
            "epsilon": float(feature["epsilon"]),
            "rf_mode_range": [
                int(feature["ic_param_min_mode"]),
                int(feature["ic_param_max_mode"]),
            ],
            "spectral_decay": float(feature["ic_param_spectral_decay"]),
            "hf_ratio_k_gt_18": float(feature["hf_ratio_k_gt_18"]),
            "model": "reported residual_fno best",
            "model_seed": 5101,
            "checkpoint_epoch": 172,
            "trajectory_index": trajectory_index,
            "rollout_horizon": float(arrays["t"][-1]),
            "terminal_relative_l2": float(feature["model_relative_l2_final"]),
            "mean_relative_l2": float(feature["model_relative_l2_mean"]),
            "maximum_relative_l2": float(feature["model_relative_l2_max"]),
            "prediction_max_energy_increase": float(
                feature["prediction_max_energy_increase"]
            ),
        },
        aggregation="trajectory panels plus all 64 canonical terminal errors",
        uncertainty="none; single deterministic rollout and individual context points",
        scale=(
            "shared symmetric linear state norm; linear absolute error; "
            "log error axes"
        ),
        qualifications=(
            "Illustrative trajectory from one trained model; not a "
            "confidence interval.",
            "Saved-time energy diagnostics do not certify state accuracy.",
        ),
    )


def build_appendix(bundle: RolloutBundle) -> FigureBuild:
    """Build the five-panel same-mechanism appendix trajectory."""
    arrays = bundle.arrays
    trajectory_index = int(arrays["trajectory_index"])
    extent = max(
        abs(float(arrays["reference"].min())),
        abs(float(arrays["reference"].max())),
        abs(float(arrays["prediction"].min())),
        abs(float(arrays["prediction"].max())),
    )
    state_norm = TwoSlopeNorm(vmin=-extent, vcenter=0.0, vmax=extent)
    with report_style():
        figure = plt.figure(figsize=(PAGE_WIDTH_IN, 4.7), constrained_layout=True)
        grid = figure.add_gridspec(
            3,
            6,
            height_ratios=(1.0, 0.075, 0.92),
        )
        axes = [
            figure.add_subplot(grid[0, 0:2]),
            figure.add_subplot(grid[0, 2:4]),
            figure.add_subplot(grid[0, 4:6]),
            figure.add_subplot(grid[2, 0:3]),
            figure.add_subplot(grid[2, 3:6]),
        ]
        state_colorbar_axis = figure.add_subplot(grid[1, 0:4])
        error_colorbar_axis = figure.add_subplot(grid[1, 4:6])
        state_image = None
        error_image = None
        for axis, key, title, cmap, norm in (
            (axes[0], "reference", panel_title("a", "Reference"), "RdBu_r", state_norm),
            (
                axes[1],
                "prediction",
                panel_title("b", "Prediction — Residual FNO"),
                "RdBu_r",
                state_norm,
            ),
            (
                axes[2],
                "absolute_error",
                panel_title("c", "Absolute state error"),
                ERROR_CMAP,
                Normalize(0.0, float(arrays["absolute_error"].max())),
            ),
        ):
            image = _heatmap(
                axis,
                arrays[key],
                x=arrays["x"],
                t=arrays["t"],
                title=title,
                cmap=cmap,
                norm=norm,
                title_fontsize=7.5,
            )
            if key == "reference":
                state_image = image
            elif key == "absolute_error":
                error_image = image
        if state_image is None or error_image is None:
            raise RuntimeError("Appendix heatmaps did not render.")
        figure.colorbar(
            state_image,
            cax=state_colorbar_axis,
            label=r"state $u$",
            orientation="horizontal",
        )
        figure.colorbar(
            error_image,
            cax=error_colorbar_axis,
            label=r"$|\widehat u-u|$",
            orientation="horizontal",
        )
        axes[3].plot(arrays["t"], arrays["relative_l2"], color=COLORS["red"])
        axes[3].set_yscale("log")
        axes[3].set_title(panel_title("d", "Relative state error"), loc="left")
        axes[3].set_xlabel(r"$t$")
        axes[3].set_ylabel("relative L2 error")
        axes[4].plot(
            arrays["t"],
            arrays["reference_energy"],
            color=COLORS["ink"],
            label="reference",
        )
        axes[4].plot(
            arrays["t"],
            arrays["prediction_energy"],
            color=COLORS["orange"],
            linestyle="--",
            label="prediction",
        )
        axes[4].set_title(panel_title("e", "Free-energy history"), loc="left")
        axes[4].set_xlabel(r"$t$")
        axes[4].set_ylabel(r"$E_\varepsilon[u]$")
        axes[4].legend(frameon=False)
        figure.suptitle(
            "Milder random-Fourier OOD-IC failure " f"(trajectory {trajectory_index})",
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return FigureBuild(
        figure_id="f1_appendix_trajectory_000",
        figure=figure,
        sources=(bundle.npz_path, bundle.json_path),
        selectors={"trajectory_index": trajectory_index},
        aggregation="single deterministic rollout",
        uncertainty="none",
        scale=(
            "shared symmetric state norm; independent absolute-error norm; "
            "log error axis"
        ),
        qualifications=(
            "Milder same-mechanism backup from one model; not an independent "
            "replication.",
        ),
    )
