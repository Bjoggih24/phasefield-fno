#!/usr/bin/env python3
"""Render report figures and tables from frozen sources.

This command never runs a model and never refits a scientific analysis.
Use ``scripts/export_report_rollout_arrays.py`` explicitly if the approved F1
rendering bundles need to be reproduced.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt

from phaseops.plotting.report.export import normalize_svg, save_figure
from phaseops.plotting.report.figure_1_stable_wrong import (
    build as build_f1,
)
from phaseops.plotting.report.figure_1_stable_wrong import (
    build_appendix as build_f1_appendix,
)
from phaseops.plotting.report.figure_2_support_intervention import build as build_f2
from phaseops.plotting.report.figure_3_support_ladder import build as build_f3
from phaseops.plotting.report.figure_4_reliability import build as build_f4
from phaseops.plotting.report.figure_5_cahn_hilliard import build as build_f5
from phaseops.plotting.report.manifest import (
    build_manifest_entry,
    write_figure_manifest,
)
from phaseops.plotting.report.sources import (
    ReportPaths,
    load_f1_inputs,
    load_f2_inputs,
    load_f3_inputs,
    load_f4_inputs,
    load_f5_inputs,
    load_rollout_bundle,
)
from phaseops.plotting.report.style import report_style
from phaseops.plotting.report.tables import write_tables
from phaseops.plotting.report.types import FigureBuild

ASSETS = ("f0", "f1", "f1_appendix", "f2", "f3", "f4", "f5", "tables")
COMMON_CODE_SOURCES = (
    "src/phaseops/plotting/report/style.py",
    "src/phaseops/plotting/report/labels.py",
    "src/phaseops/plotting/report/sources.py",
    "src/phaseops/plotting/report/export.py",
    "src/phaseops/plotting/report/manifest.py",
    "src/phaseops/plotting/report/types.py",
    "scripts/build_report_assets.py",
)
ASSET_BUILDERS = {
    "f1_stable_wrong": "src/phaseops/plotting/report/figure_1_stable_wrong.py",
    "f1_appendix_trajectory_000": (
        "src/phaseops/plotting/report/figure_1_stable_wrong.py"
    ),
    "f2_support_intervention": (
        "src/phaseops/plotting/report/figure_2_support_intervention.py"
    ),
    "f3_support_ladder": "src/phaseops/plotting/report/figure_3_support_ladder.py",
    "f4_reliability": "src/phaseops/plotting/report/figure_4_reliability.py",
    "f5_cahn_hilliard": ("src/phaseops/plotting/report/figure_5_cahn_hilliard.py"),
}
REVIEW_DIRECTORIES = {
    "f0": "f0",
    "f1": "f1",
    "f1_appendix": "f1",
    "f2": "f2",
    "f3": "f3",
    "f4": "f4",
    "f5": "f5",
}
ASSET_TEXT = {
    "f0_workflow": (
        "Study workflow",
        "Saved PDE states feed one-step learning, autoregressive rollout, "
        "and three distinct diagnostic branches.",
    ),
    "f1_stable_wrong": (
        "Allen–Cahn OOD-IC rollout (trajectory 1)",
        "A smooth, energy-dissipative Allen–Cahn rollout can still be strongly "
        "state-inaccurate under an initial-condition support shift.",
    ),
    "f1_appendix_trajectory_000": (
        "Milder random-Fourier OOD-IC failure (trajectory 0)",
        "Trajectory 0 provides a milder failure from the same random-Fourier "
        "OOD-IC mechanism.",
    ),
    "f2_support_intervention": (
        "Training-support intervention",
        "Increasing sample count inside unchanged support barely changes "
        "difficult OOD-IC error, whereas widening represented support produces "
        "a much larger improvement with near-support tradeoffs.",
    ),
    "f3_support_ladder": (
        "Matched-budget support ladder",
        "Under a matched training budget, the best support breadth depends on "
        "both the evaluation shell and the rollout-error target.",
    ),
    "f4_reliability": (
        "Support distance and terminal rollout error",
        "Frozen empirical support distance strongly organizes narrow-support "
        "error, while broader support produces weaker or more gradual "
        "terminal-error relationships.",
    ),
    "f5_cahn_hilliard": (
        "Cahn–Hilliard mean enforcement",
        "Hard Cahn–Hilliard mean enforcement suppresses discrete drift to "
        "floating-point scale without guaranteeing lower state error.",
    ),
}


def _code_sources(paths: ReportPaths, asset_id: str) -> tuple[Path, ...]:
    """Return deterministic rendering-code provenance for one asset."""
    relative = list(COMMON_CODE_SOURCES)
    builder = ASSET_BUILDERS.get(asset_id)
    if builder is not None:
        relative.append(builder)
    if asset_id == "f0_workflow":
        relative.append("report/figures/source/f0_workflow.tex")
    return tuple(paths.root / path for path in relative)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        choices=("all", *ASSETS),
        default="all",
        help="Build one asset or the complete selected set.",
    )
    parser.add_argument(
        "--variant",
        choices=("selected", "review"),
        default="selected",
        help="Write selected tracked assets or private review variants.",
    )
    parser.add_argument(
        "--strict-f0",
        action="store_true",
        help="Fail if the TikZ/PDF conversion toolchain is unavailable.",
    )
    return parser


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copyfile(source, temporary)
        if destination.suffix == ".svg":
            normalize_svg(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _external_tool_versions() -> dict[str, str]:
    """Return stable first-line versions for the optional F0 toolchain."""
    commands = {
        "latexmk": ("latexmk", "-v"),
        "pdflatex": ("pdflatex", "--version"),
        "pdftocairo": ("pdftocairo", "-v"),
    }
    versions: dict[str, str] = {}
    for name, command in commands.items():
        if shutil.which(command[0]) is None:
            continue
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        output = (result.stdout + result.stderr).strip().splitlines()
        versions[name] = output[0] if output else "available; version unavailable"
    return versions


def _build_f0(
    paths: ReportPaths,
    output_dir: Path,
    *,
    strict: bool,
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    source = paths.root / "report/figures/source/f0_workflow.tex"
    required = ("latexmk", "pdftocairo")
    missing = tuple(command for command in required if shutil.which(command) is None)
    if missing:
        message = "F0 skipped; missing tool(s): " + ", ".join(missing)
        if strict:
            raise RuntimeError(message)
        print(message)
        return (), (message,)
    with tempfile.TemporaryDirectory(prefix="phaseops-f0-") as directory:
        build_dir = Path(directory)
        subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={build_dir}",
                str(source),
            ],
            cwd=paths.root,
            check=True,
            capture_output=True,
            text=True,
        )
        pdf_source = build_dir / "f0_workflow.pdf"
        svg_source = build_dir / "f0_workflow.svg"
        png_prefix = build_dir / "f0_workflow"
        subprocess.run(
            ["pdftocairo", "-svg", str(pdf_source), str(svg_source)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "pdftocairo",
                "-png",
                "-singlefile",
                "-r",
                "180",
                str(pdf_source),
                str(png_prefix),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        outputs = tuple(
            output_dir / f"f0_workflow.{suffix}" for suffix in ("pdf", "svg", "png")
        )
        for source_path, destination in zip(
            (pdf_source, svg_source, png_prefix.with_suffix(".png")),
            outputs,
            strict=True,
        ):
            _atomic_copy(source_path, destination)
    return outputs, ()


def _figure_builders(
    paths: ReportPaths,
    *,
    review: bool,
) -> dict[str, Callable[[], FigureBuild]]:
    return {
        "f1": lambda: build_f1(load_f1_inputs(paths, 1)),
        "f1_appendix": lambda: build_f1_appendix(load_rollout_bundle(paths, 0)),
        "f2": lambda: build_f2(
            load_f2_inputs(paths),
            variant="facet_scale" if review else "selected",
        ),
        "f3": lambda: build_f3(
            load_f3_inputs(paths),
            variant="reduced_text" if review else "selected",
        ),
        "f4": lambda: build_f4(
            load_f4_inputs(paths),
            variant="evidence_strip" if review else "selected",
        ),
        "f5": lambda: build_f5(load_f5_inputs(paths)),
    }


def _review_contact_sheet(
    paths: ReportPaths,
    output_dir: Path,
    *,
    grayscale: bool,
) -> tuple[dict[str, object], tuple[Path, ...]]:
    stems = (
        "f0_workflow",
        "f1_stable_wrong",
        "f2_support_intervention",
        "f3_support_ladder",
        "f4_reliability",
        "f5_cahn_hilliard",
    )
    sources = tuple(paths.report_figures / f"{stem}.png" for stem in stems)
    with report_style():
        figure, axes = plt.subplots(
            3,
            2,
            figsize=(10.0, 12.0),
            constrained_layout=True,
        )
        for axis, stem, source in zip(axes.flat, stems, sources, strict=True):
            image = plt.imread(source)
            if grayscale:
                image = (
                    0.2126 * image[..., 0]
                    + 0.7152 * image[..., 1]
                    + 0.0722 * image[..., 2]
                )
                axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                axis.imshow(image)
            axis.set_title(stem.replace("_", " "), fontsize=9)
            axis.axis("off")
    stem = "grayscale-contact-sheet" if grayscale else "selected-assets-contact-sheet"
    outputs = save_figure(figure, output_dir, stem, formats=("png",))
    dimensions = tuple(float(value) for value in figure.get_size_inches())
    dpi = float(figure.dpi)
    plt.close(figure)
    entry = build_manifest_entry(
        root=paths.root,
        asset_id=stem.replace("-", "_"),
        sources=sources,
        code_sources=_code_sources(paths, stem.replace("-", "_")),
        outputs=outputs,
        selectors={"assets": list(stems), "grayscale": grayscale},
        aggregation="visual review composition only",
        uncertainty="inherited from source figures",
        scale="review rendering; source figure scales are unchanged",
        variant="review",
        command=(
            ".venv/bin/python scripts/build_report_assets.py "
            "--asset all --variant review"
        ),
        title=stem.replace("-", " ").title(),
        message="Visual review of all selected report figures.",
        dimensions_inches=dimensions,
        dpi=dpi,
        qualifications=("Private review artifact; not scientific evidence.",),
    )
    return entry, outputs


def main() -> None:
    args = _parser().parse_args()
    paths = ReportPaths.discover()
    review = args.variant == "review"
    output_dir = (
        paths.root / "report-work/figure-review/part3b-refinement"
        if review
        else paths.report_figures
    )
    requested = ASSETS if args.asset == "all" else (args.asset,)
    entries: list[dict[str, object]] = []
    command = (
        f".venv/bin/python scripts/build_report_assets.py "
        f"--asset {args.asset} --variant {args.variant}"
        + (" --strict-f0" if args.strict_f0 else "")
    )

    if "f0" in requested:
        f0_output_dir = output_dir / "f0" if review else output_dir
        outputs, warnings = _build_f0(
            paths,
            f0_output_dir,
            strict=args.strict_f0,
        )
        if outputs:
            image = plt.imread(next(path for path in outputs if path.suffix == ".png"))
            dimensions = (image.shape[1] / 180.0, image.shape[0] / 180.0)
            dpi: float | None = 180.0
        else:
            dimensions = None
            dpi = None
        title, message = ASSET_TEXT["f0_workflow"]
        entries.append(
            build_manifest_entry(
                root=paths.root,
                asset_id="f0_workflow",
                sources=(),
                code_sources=_code_sources(paths, "f0_workflow"),
                outputs=outputs,
                selectors={"content": "solver-to-reliability workflow"},
                aggregation="conceptual workflow; no scientific values",
                uncertainty="not applicable",
                scale="not applicable",
                variant=args.variant,
                command=command,
                title=title,
                message=message,
                dimensions_inches=dimensions,
                dpi=dpi,
                warnings=warnings,
                qualifications=(
                    "Conceptual schematic; it contains no quantitative evidence.",
                ),
            )
        )
        for output in outputs:
            print(f"Wrote {output.relative_to(paths.root)}")

    builders = _figure_builders(paths, review=review)
    for asset in requested:
        if asset not in builders:
            continue
        build = builders[asset]()
        asset_output_dir = (
            output_dir / REVIEW_DIRECTORIES[asset] if review else output_dir
        )
        outputs = save_figure(build.figure, asset_output_dir, build.figure_id)
        dimensions = tuple(float(value) for value in build.figure.get_size_inches())
        dpi = float(build.figure.dpi)
        title, message = ASSET_TEXT[build.figure_id]
        entries.append(
            build_manifest_entry(
                root=paths.root,
                asset_id=build.figure_id,
                sources=build.sources,
                code_sources=_code_sources(paths, build.figure_id),
                outputs=outputs,
                selectors=build.selectors,
                aggregation=build.aggregation,
                uncertainty=build.uncertainty,
                scale=build.scale,
                variant=build.variant if not review else "review",
                command=command,
                title=title,
                message=message,
                dimensions_inches=dimensions,
                dpi=dpi,
                warnings=build.warnings,
                qualifications=build.qualifications,
            )
        )
        plt.close(build.figure)
        for output in outputs:
            print(f"Wrote {output.relative_to(paths.root)}")

    if "tables" in requested:
        if review:
            print("Tables are selected assets; review mode skips table generation.")
        else:
            for output in write_tables(paths):
                print(f"Wrote {output.relative_to(paths.root)}")

    if review and args.asset == "all":
        for grayscale in (False, True):
            entry, outputs = _review_contact_sheet(
                paths,
                output_dir,
                grayscale=grayscale,
            )
            entries.append(entry)
            for output in outputs:
                print(f"Wrote {output.relative_to(paths.root)}")

    manifest_path = output_dir / (
        "review-manifest.json" if review else "figure_manifest.json"
    )
    if entries:
        if args.asset != "all" and manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            replaced = {str(entry["asset_id"]) for entry in entries}
            entries.extend(
                entry
                for entry in existing.get("assets", [])
                if str(entry["asset_id"]) not in replaced
            )
        write_figure_manifest(
            manifest_path,
            root=paths.root,
            entries=entries,
            external_tools=_external_tool_versions(),
        )
        print(f"Wrote {manifest_path.relative_to(paths.root)}")


if __name__ == "__main__":
    main()
