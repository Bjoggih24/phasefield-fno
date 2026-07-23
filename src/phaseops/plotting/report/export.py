"""Deterministic multi-format figure export."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure

FORMATS = ("pdf", "svg", "png")


def normalize_svg(path: str | Path) -> None:
    """Remove backend-added trailing whitespace from an SVG deterministically."""
    svg = Path(path)
    normalized = "\n".join(line.rstrip() for line in svg.read_text().splitlines())
    svg.write_text(normalized + "\n", encoding="utf-8")


def save_figure(
    figure: Figure,
    output_dir: str | Path,
    stem: str,
    *,
    formats: tuple[str, ...] = FORMATS,
) -> tuple[Path, ...]:
    """Atomically save a figure with normalized metadata."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix in formats:
        if suffix not in FORMATS:
            raise ValueError(f"Unsupported report figure format: {suffix!r}.")
        output = destination / f"{stem}.{suffix}"
        with tempfile.NamedTemporaryFile(
            prefix=f".{stem}.",
            suffix=f".{suffix}",
            dir=destination,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        try:
            options: dict[str, Any] = {
                "format": suffix,
                "bbox_inches": "tight",
                "pad_inches": 0.04,
            }
            if suffix == "png":
                options["metadata"] = {"Software": "phaseops.plotting.report"}
            elif suffix == "svg":
                options["metadata"] = {
                    "Creator": "phaseops.plotting.report",
                    "Date": None,
                }
            else:
                options["metadata"] = {
                    "Creator": "phaseops.plotting.report",
                    "Producer": "phaseops.plotting.report",
                    "CreationDate": None,
                    "ModDate": None,
                }
            with mpl.rc_context({"svg.hashsalt": "phaseops-report-assets-v1"}):
                figure.savefig(temporary, **options)
            if suffix == "svg":
                normalize_svg(temporary)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        outputs.append(output)
    return tuple(outputs)
