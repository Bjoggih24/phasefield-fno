"""Shared Matplotlib style for report-facing assets."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

PAGE_WIDTH_IN = 6.5
HALF_WIDTH_IN = 3.2
DPI = 180
STYLE_VERSION = "phaseops-report-v1.1"

COLORS = {
    "ink": "#202124",
    "muted": "#687078",
    "grid": "#D7DBDF",
    "blue": "#276FBF",
    "orange": "#D97904",
    "green": "#2A8C6A",
    "purple": "#7A5195",
    "red": "#B23A48",
}
METHOD_COLORS = {
    "baseline_original_512": COLORS["blue"],
    "same_ic_1024": COLORS["orange"],
    "wide_ic_512": COLORS["green"],
    "baseline": COLORS["blue"],
    "mass_penalty_l1": COLORS["orange"],
    "mass_projection": COLORS["green"],
    "mean_free_residual": COLORS["purple"],
}
METHOD_MARKERS = {
    "baseline_original_512": "o",
    "same_ic_1024": "s",
    "wide_ic_512": "^",
    "baseline": "o",
    "mass_penalty_l1": "s",
    "mass_projection": "^",
    "mean_free_residual": "D",
}
LINE_STYLES = {
    "reference": "-",
    "prediction": "--",
    "strong_breakpoint": "-",
    "qualified_breakpoint": "--",
}
SHELL_COLORS = {
    "a0": "#2A6F97",
    "a1": "#4D908E",
    "a2": "#90BE6D",
    "a3": "#F9C74F",
    "a4": "#F3722C",
}
SHELL_MARKERS = {
    "a0": "o",
    "a1": "s",
    "a2": "^",
    "a3": "D",
    "a4": "P",
}
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "phaseops_report_error",
    ("#F7FBFF", "#6BAED6", "#08306B"),
)


def panel_title(letter: str, title: str) -> str:
    """Return the shared parenthesized report-panel title."""
    return f"({letter}) {title}"


@contextmanager
def report_style() -> Iterator[None]:
    """Apply deterministic, accessible figure defaults locally."""
    with mpl.rc_context(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.7,
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "axes.grid": False,
            "svg.hashsalt": "phaseops-report-assets-v1",
            "pdf.compression": 9,
        }
    ):
        yield
