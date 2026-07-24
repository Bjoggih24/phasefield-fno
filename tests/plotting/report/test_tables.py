"""Report-table aggregation tests."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from phaseops.plotting.report.sources import ReportPaths
from phaseops.plotting.report.tables import (
    build_ac_interventions,
    build_ch_structure,
    build_t1,
)


def test_t1_has_both_equations_and_frozen_metric() -> None:
    table, _ = build_t1(ReportPaths.discover())
    assert table["equation"].tolist() == ["allen_cahn", "cahn_hilliard"]
    assert set(table["metric"]) == {"test mean per-sample relative L2"}
    assert np.all(table["residual_fno_best"] < table["direct_fno_best"])


def test_ac_compact_table_retains_complete_machine_source() -> None:
    compact, complete, _ = build_ac_interventions(ReportPaths.discover())
    assert len(compact) == 4
    assert compact["intervention"].nunique() == 4
    assert complete["intervention"].nunique() == 4
    assert len(complete) > len(compact)
    percent_columns = [
        column
        for column in compact.columns
        if column.endswith("_percent_change_vs_baseline")
    ]
    assert np.any(compact[percent_columns].to_numpy() > 0.0)
    assert np.any(compact[percent_columns].to_numpy() < 0.0)


def test_ch_table_contains_soft_hard_and_mean_free_methods() -> None:
    table, _ = build_ch_structure(ReportPaths.discover())
    assert set(table["method"]) == {
        "baseline",
        "mass_penalty_l1",
        "mass_penalty_l10",
        "mass_penalty_l100",
        "mass_projection",
        "mean_free_residual",
    }
    assert len(table) == 24
    assert (table["n_seeds"] == 3).all()


def test_table_manifest_records_rendering_code_provenance() -> None:
    paths = ReportPaths.discover()
    manifest = json.loads(
        (paths.report_tables / "table_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == "1.1"
    assert manifest["build_head_commit"] == manifest["git_commit"]
    required = {
        "src/phaseops/plotting/report/tables.py",
        "src/phaseops/plotting/report/sources.py",
        "src/phaseops/plotting/report/labels.py",
        "src/phaseops/plotting/report/manifest.py",
        "scripts/build_report_assets.py",
    }
    for table in manifest["tables"]:
        paths_in_manifest = [source["path"] for source in table["code_sources"]]
        assert paths_in_manifest == sorted(paths_in_manifest)
        assert set(paths_in_manifest) == required
        for source in table["code_sources"]:
            path = paths.root / source["path"]
            assert path.is_file()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
