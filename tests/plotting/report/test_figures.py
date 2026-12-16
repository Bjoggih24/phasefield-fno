"""Rendering-contract tests for report figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.markers import MarkerStyle

from phaseops.plotting.report.export import save_figure
from phaseops.plotting.report.figure_1_stable_wrong import (
    build as build_f1,
)
from phaseops.plotting.report.figure_1_stable_wrong import (
    build_appendix as build_f1_appendix,
)
from phaseops.plotting.report.figure_2_support_intervention import build as build_f2
from phaseops.plotting.report.figure_3_support_ladder import build as build_f3
from phaseops.plotting.report.figure_4_reliability import build as build_f4
from phaseops.plotting.report.figure_5_cahn_hilliard import (
    DISPLAY_FLOOR,
    display_mass_drift,
)
from phaseops.plotting.report.figure_5_cahn_hilliard import (
    build as build_f5,
)
from phaseops.plotting.report.labels import BREAKPOINT_EVIDENCE_LABELS
from phaseops.plotting.report.manifest import (
    MANIFEST_SCHEMA_VERSION,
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
from phaseops.plotting.report.style import COLORS, SHELL_MARKERS, STYLE_VERSION
from phaseops.plotting.report.types import SeedComparison

SELECTED_ASSETS = {
    "f0_workflow",
    "f1_appendix_trajectory_000",
    "f1_stable_wrong",
    "f2_support_intervention",
    "f3_support_ladder",
    "f4_reliability",
    "f5_cahn_hilliard",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_f1_bundles_load_without_inference_and_share_state_norm() -> None:
    paths = ReportPaths.discover()
    for index in (0, 1):
        bundle = load_rollout_bundle(paths, index)
        arrays = bundle.arrays
        assert arrays["reference"].shape == arrays["prediction"].shape
        np.testing.assert_allclose(
            arrays["signed_error"],
            arrays["prediction"] - arrays["reference"],
        )
        np.testing.assert_allclose(
            arrays["absolute_error"],
            abs(arrays["signed_error"]),
        )
        assert arrays["t"].shape == (arrays["reference"].shape[0],)
        assert arrays["x"].shape == (arrays["reference"].shape[1],)
        assert bundle.metadata["trajectory_index"] == index
        assert bundle.metadata["checkpoint_epoch"] == 172
        assert bundle.metadata["seed"] == 5101
        assert bundle.metadata["prediction_mode"] == "residual"
        for name, description in bundle.metadata["arrays"].items():
            assert list(arrays[name].shape) == description["shape"]
            assert str(arrays[name].dtype) == description["dtype"]
            assert np.all(np.isfinite(arrays[name]))
        assert all(
            check["absolute_difference"] <= check["allowed_difference"]
            and check["rounded_6_significant_equal"]
            for check in bundle.metadata["metric_comparison"].values()
        )
        assert {
            check["validation_category"]
            for check in bundle.metadata["metric_comparison"].values()
        } == {"error", "physical"}
        for name in (
            "reference_max_energy_increase",
            "prediction_max_energy_increase",
        ):
            check = bundle.metadata["metric_comparison"][name]
            assert check["canonical"] == 0.0
            assert check["computed"] == 0.0
            assert check["absolute_difference"] <= check["allowed_difference"]
    build = build_f1(load_f1_inputs(paths, 1))
    state_axes = build.figure.axes[:2]
    assert state_axes[0].collections[0].norm is state_axes[1].collections[0].norm
    assert build.figure.axes[2].collections[0].norm.vmin == 0.0
    assert build.figure.axes[3].get_yscale() == "log"
    assert build.figure.axes[6].get_ylabel() == r"state $u$"
    assert build.figure.axes[7].get_ylabel() == r"$|\widehat u-u|$"
    assert any(
        text.get_text().replace("\n", " ") == "no positive saved-step increment"
        for text in build.figure.axes[4].texts
    )
    assert all(axis.collections[0].get_rasterized() for axis in build.figure.axes[:3])
    assert [axis.get_title(loc="left") for axis in build.figure.axes[:6]] == [
        "(a) Reference",
        "(b) Residual FNO prediction",
        "(c) Absolute state error",
        "(d) Relative state error",
        "(e) Free-energy history",
        "(f) OOD-IC bundle context",
    ]
    assert build.figure._suptitle.get_text() == (
        "Allen-Cahn OOD-IC rollout (trajectory 1)"
    )
    build.figure.canvas.draw()
    renderer = build.figure.canvas.get_renderer()
    energy = build.figure.axes[4]
    context = build.figure.axes[5]

    # F1 uses direct energy-curve labels rather than a conventional legend.
    assert energy.get_legend() is None

    energy_text = {text.get_text(): text for text in energy.texts}
    expected_energy_text = {
        "reference",
        "prediction",
        "no positive\nsaved-step\nincrement",
    }
    assert expected_energy_text <= set(energy_text)

    # Every direct label and the saved-step note must remain within panel (e).
    for label in expected_energy_text:
        extent = (
            energy_text[label]
            .get_window_extent(renderer)
            .transformed(energy.transAxes.inverted())
        )
        assert extent.x0 >= 0.0
        assert extent.x1 <= 1.0
        assert extent.y0 >= 0.0
        assert extent.y1 <= 1.0

    # Single-model scope belongs in the report caption, not as floating panel text.
    context_text = {text.get_text() for text in context.texts}
    assert "one trained model\n· 64 trajectories" not in context_text
    context_marks = {
        collection.get_gid(): collection
        for collection in context.collections
        if collection.get_gid()
    }
    assert {"f1-trajectory-0", "f1-trajectory-1", "f1-bundle-maximum"} <= set(
        context_marks
    )
    maximum = context_marks["f1-bundle-maximum"]
    expected_diamond = (
        MarkerStyle("D").get_path().transformed(MarkerStyle("D").get_transform())
    )
    np.testing.assert_allclose(
        maximum.get_paths()[0].vertices,
        expected_diamond.vertices,
    )
    np.testing.assert_allclose(maximum.get_facecolors()[0], to_rgba(COLORS["blue"]))
    np.testing.assert_allclose(maximum.get_edgecolors()[0], to_rgba("white"))
    assert maximum.get_linewidths()[0] == 0.5
    number = build.figure.number
    plt.close(build.figure)
    assert not plt.fignum_exists(number)

    appendix = build_f1_appendix(load_rollout_bundle(paths, 0))
    assert len(appendix.figure.axes) == 7
    assert all(
        axis.collections[0].get_rasterized() for axis in appendix.figure.axes[:3]
    )
    assert appendix.figure.axes[0].collections[0].norm is (
        appendix.figure.axes[1].collections[0].norm
    )
    assert appendix.figure.axes[2].collections[0].norm.vmin == 0.0
    assert appendix.figure.axes[5].get_xlabel() == r"state $u$"
    assert appendix.figure.axes[6].get_xlabel() == r"$|\widehat u-u|$"
    assert appendix.figure._suptitle.get_text() == (
        "Milder random-Fourier OOD-IC failure (trajectory 0)"
    )
    plt.close(appendix.figure)


def test_f4_draws_only_the_frozen_selected_relations() -> None:
    build = build_f4(load_f4_inputs(ReportPaths.discover()))
    build.figure.canvas.draw()
    panels = build.figure.axes[:4]
    assert len(panels[0].lines) > 0
    assert len(panels[1].lines) > 0
    assert len(panels[2].lines) == 0
    assert len(panels[3].lines) == 5
    assert all(
        line.get_gid().startswith("f4-s0-segmented-") for line in panels[0].lines[:-1]
    )
    assert panels[0].lines[-1].get_gid() == "f4-s0-breakpoint"
    assert any(
        patch.get_gid() == "f4-s0-breakpoint-band" for patch in panels[0].patches
    )
    assert all(
        line.get_gid().startswith("f4-s1-segmented-") for line in panels[1].lines[:-1]
    )
    assert panels[1].lines[-1].get_gid() == "f4-s1-breakpoint"
    assert any(
        patch.get_gid() == "f4-s1-breakpoint-band" for patch in panels[1].patches
    )
    assert all(line.get_gid().startswith("f4-s3-linear-") for line in panels[3].lines)
    gaps = [
        right.get_position().x0 - left.get_position().x1
        for left, right in zip(panels[:-1], panels[1:], strict=True)
    ]
    assert max(gaps) <= 1.1 * min(gaps)
    assert panels[0].get_legend() is None
    assert len(build.figure.legends) == 1
    assert build.figure.legends[0].get_title().get_text() == "Evaluation shell"
    assert build.figure.legends[0].get_frame().get_visible()
    assert {
        handle.get_marker() for handle in build.figure.legends[0].legend_handles
    } == set(SHELL_MARKERS.values())
    evidence = [axis.texts[0].get_text() for axis in panels]
    assert evidence == list(BREAKPOINT_EVIDENCE_LABELS.values())
    assert evidence == [
        "Clear slope reduction",
        "Bend location uncertain",
        "No reportable breakpoint",
        "Linear fit preferred",
    ]
    plt.close(build.figure)


def test_f4_limits_curves_to_observed_distances_in_each_shell() -> None:
    inputs = load_f4_inputs(ReportPaths.discover())
    build = build_f4(inputs)
    for index, shape in ((0, "segmented"), (1, "segmented"), (3, "linear")):
        support = f"s{index}"
        lines = {line.get_gid(): line for line in build.figure.axes[index].lines}
        rows = inputs.trajectories.loc[inputs.trajectories["support_level"] == support]
        for shell, group in rows.groupby("shell"):
            observed = group["support_distance_knn_mean"]
            x = lines[f"f4-{support}-{shape}-{shell}"].get_xdata()
            assert np.all(np.diff(x) > 0)
            np.testing.assert_allclose(x[[0, -1]], [observed.min(), observed.max()])
    plt.close(build.figure)


def test_display_mass_floor_does_not_mutate_source() -> None:
    source = np.asarray([0.0, 1.0e-20, 1.0e-8])
    original = source.copy()
    rendered = display_mass_drift(source)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(
        rendered,
        np.asarray([DISPLAY_FLOOR, DISPLAY_FLOOR, 1.0e-8]),
    )


def test_all_selected_figure_builders_smoke() -> None:
    paths = ReportPaths.discover()
    builds = (
        build_f2(load_f2_inputs(paths)),
        build_f3(load_f3_inputs(paths)),
        build_f4(load_f4_inputs(paths)),
        build_f5(load_f5_inputs(paths)),
    )
    for build in builds:
        assert build.figure.axes
        plt.close(build.figure)


def test_synthetic_f2_figure_builds_and_exports(tmp_path) -> None:
    methods = (
        "baseline_original_512",
        "same_ic_1024",
        "wide_ic_512",
    )
    evaluations = (
        "id",
        "ood_epsilon_high",
        "ood_epsilon_low",
        "ood_initial_conditions",
    )
    rows = []
    for method_index, method in enumerate(methods):
        for evaluation_index, evaluation in enumerate(evaluations):
            for seed in (1, 2, 3):
                rows.append(
                    {
                        "method": method,
                        "eval_dataset": evaluation,
                        "seed": seed,
                        "model_final_relL2": (
                            1.0e-3
                            * (method_index + 1)
                            * (evaluation_index + 1)
                            * (1.0 + 0.05 * seed)
                        ),
                    }
                )
    by_seed = pd.DataFrame(rows)
    summary = (
        by_seed.groupby(["method", "eval_dataset"], sort=False)["model_final_relL2"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "model_final_relL2_mean",
                "std": "model_final_relL2_std",
            }
        )
    )
    build = build_f2(SeedComparison(by_seed, summary, ()))
    assert len(build.figure.axes) == 4
    assert all(axis.get_yscale() == "log" for axis in build.figure.axes)
    annotations = build.figure.axes[3].texts
    assert len(annotations) == 1
    assert annotations[0].get_position() == (0.02, 0.72)
    assert "Original/widened error ratio" in annotations[0].get_text()
    assert len(build.figure.legends) == 1
    assert [text.get_text() for text in build.figure.legends[0].get_texts()] == [
        "colored marker: trained-model seed",
        "black diamond and whisker: mean ± SD, n=3",
    ]
    outputs = save_figure(build.figure, tmp_path, build.figure_id)
    assert {path.suffix for path in outputs} == {".pdf", ".svg", ".png"}
    number = build.figure.number
    plt.close(build.figure)
    assert not plt.fignum_exists(number)


def test_multi_format_export_and_manifest_are_deterministic(tmp_path) -> None:
    figure, axis = plt.subplots(figsize=(2, 1.5))
    axis.plot([0, 1], [0, 1])
    outputs = save_figure(figure, tmp_path, "smoke")
    assert [path.suffix for path in outputs] == [".pdf", ".svg", ".png"]
    svg = next(path for path in outputs if path.suffix == ".svg")
    assert all(line == line.rstrip() for line in svg.read_text().splitlines())
    root = tmp_path
    source = root / "source.csv"
    source.write_text("x,y\n0,0\n", encoding="utf-8")
    code_source = root / "builder.py"
    code_source.write_text("pass\n", encoding="utf-8")
    entry = build_manifest_entry(
        root=root,
        asset_id="smoke",
        sources=(source,),
        code_sources=(code_source,),
        outputs=outputs,
        selectors={"z": 2, "a": 1},
        aggregation="none",
        uncertainty="none",
        scale="linear",
        variant="selected",
        command="test",
        title="Smoke",
        message="Synthetic manifest smoke test.",
        dimensions_inches=(2.0, 1.5),
        dpi=float(figure.dpi),
    )
    manifest_path = root / "manifest.json"
    write_figure_manifest(manifest_path, root=root, entries=[entry])
    first = manifest_path.read_bytes()
    write_figure_manifest(manifest_path, root=root, entries=[entry])
    assert manifest_path.read_bytes() == first
    payload = json.loads(first)
    assert payload["schema_version"] == MANIFEST_SCHEMA_VERSION == "1.1"
    assert payload["build_head_commit"] == payload["git_commit"]
    assert payload["assets"][0]["asset_id"] == "smoke"
    assert payload["assets"][0]["code_sources"][0]["path"] == "builder.py"
    assert all(len(item["sha256"]) == 64 for item in payload["assets"][0]["outputs"])
    plt.close(figure)


def test_f3_cell_labels_distinguish_errors_and_contrast_with_the_background() -> None:
    figure = build_f3(load_f3_inputs(ReportPaths.discover())).figure
    for axis in figure.axes[:3]:
        image = axis.images[0]
        cells = np.asarray(image.get_array())
        assert len(axis.texts) == cells.size == 20
        for label in axis.texts:
            col, row = label.get_position()
            value = cells[row, col]
            rgb = np.asarray(image.to_rgba(value)[:3])
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
            background = linear @ [0.2126, 0.7152, 0.0722]
            ink = {"black": 0.0, "white": 1.0}[label.get_color()]
            assert (max(background, ink) + 0.05) / (min(background, ink) + 0.05) >= 4.5
            assert label.get_text() in {f"{value:.2g}", f"{value:.3g}"}
        for col in range(5):
            labels = [t.get_text() for t in axis.texts if t.get_position()[0] == col]
            assert len(set(labels)) == len(set(cells[:, col]))
    assert {"0.0395", "0.0386"} <= {t.get_text() for t in figure.axes[1].texts}
    plt.close(figure)


def test_panel_titles_and_f3_f5_explanatory_contracts() -> None:
    paths = ReportPaths.discover()
    f2 = build_f2(load_f2_inputs(paths))
    f3 = build_f3(load_f3_inputs(paths))
    f5 = build_f5(load_f5_inputs(paths))
    for build, count in ((f2, 4), (f3, 3), (f5, 4)):
        assert all(
            axis.get_title(loc="left").startswith(f"({chr(97 + index)})")
            for index, axis in enumerate(build.figure.axes[:count])
        )
    assert any(
        text.get_text() == "★ lowest mean error within each shell and target"
        for text in f3.figure.texts
    )
    assert f3.selectors["dataset_trajectory_budget_per_support"] == 512
    assert "training_budget_per_support" not in f3.selectors
    assert f5.figure.axes[0].get_ylabel() == "mean peak absolute drift"
    assert DISPLAY_FLOOR == 1e-18
    assert all(not axis.lines for axis in f5.figure.axes[:4])
    assert any(axis.lines for axis in f5.figure.axes[4:8])
    assert all(
        any(
            collection.get_gid()
            and collection.get_gid().startswith("f5-drift-")
            and collection.get_gid().endswith("-mean")
            for collection in axis.collections
        )
        for axis in f5.figure.axes[:4]
    )
    assert STYLE_VERSION == "phaseops-report-v1.2"
    for build in (f2, f3, f5):
        plt.close(build.figure)


def test_selected_canonical_assets_match_their_manifest() -> None:
    paths = ReportPaths.discover()
    manifest_path = paths.report_figures / "figure_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.1"
    assert payload["build_head_commit"] == payload["git_commit"]
    assert {item["asset_id"] for item in payload["assets"]} == SELECTED_ASSETS
    common = {
        "src/phaseops/plotting/report/style.py",
        "src/phaseops/plotting/report/labels.py",
        "src/phaseops/plotting/report/sources.py",
        "src/phaseops/plotting/report/export.py",
        "src/phaseops/plotting/report/manifest.py",
        "src/phaseops/plotting/report/types.py",
        "scripts/build_report_assets.py",
    }
    builders = {
        "f1_stable_wrong": "figure_1_stable_wrong.py",
        "f1_appendix_trajectory_000": "figure_1_stable_wrong.py",
        "f2_support_intervention": "figure_2_support_intervention.py",
        "f3_support_ladder": "figure_3_support_ladder.py",
        "f4_reliability": "figure_4_reliability.py",
        "f5_cahn_hilliard": "figure_5_cahn_hilliard.py",
    }
    for item in payload["assets"]:
        code_paths = [source["path"] for source in item["code_sources"]]
        assert code_paths == sorted(code_paths)
        assert common <= set(code_paths)
        if item["asset_id"] == "f0_workflow":
            assert "report/figures/source/f0_workflow.tex" in code_paths
            assert item["sources"] == []
        else:
            assert any(path.endswith(builders[item["asset_id"]]) for path in code_paths)
        for source in item["code_sources"]:
            path = paths.root / source["path"]
            assert path.is_file()
            assert _sha256(path) == source["sha256"]
        outputs = item["outputs"]
        assert {Path(output["path"]).suffix for output in outputs} == {
            ".pdf",
            ".svg",
            ".png",
        }
        for output in outputs:
            path = paths.root / output["path"]
            assert path.is_file()
            assert _sha256(path) == output["sha256"]
