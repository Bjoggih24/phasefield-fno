#!/usr/bin/env python3
"""Explicitly export the two approved Allen--Cahn report rollouts.

This is the only report-asset command that runs a model.  It uses the frozen
reported checkpoint and dataset, validates the resulting scalar metrics against
the canonical rollout CSV, and writes only report-rendering bundles.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phaseops.artifacts import (
    MANIFEST_FIELDS,
    load_manifest,
    sha256_file,
    write_checksums,
    write_manifest,
)
from phaseops.data.storage import load_trajectory_dataset
from phaseops.equations.energy import mass, max_energy_increase, phase_field_energy
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.metrics.errors import (
    mse_over_time,
    relative_l2_error_over_time,
)
from phaseops.paths import DEFAULT_PATHS
from phaseops.plotting.report.sources import ReportPaths, select_unique
from phaseops.training.checkpoints import (
    checkpoint_metadata,
    load_fno_checkpoint,
    resolve_checkpoint_prediction_mode,
)
from phaseops.training.rollout import rollout_on_trajectory
from phaseops.training.supervised import build_one_step_config, resolve_device

TRAJECTORY_INDICES = (0, 1)
DATASET = Path("artifacts/datasets/allen_cahn/ood/initial_conditions.npz")
CHECKPOINT = Path(
    "artifacts/checkpoints/reported/allen_cahn/residual_fno/best_model.pt"
)
CANONICAL_METRICS = Path(
    "artifacts/rollouts/reported/allen_cahn/"
    "ood_initial_conditions/rollout_metrics.csv"
)
SOURCE_CONFIG = Path(
    "configs/evaluation/seed_sensitivity/allen_cahn/"
    "seed5101/ood_initial_conditions.yaml"
)
EXPECTED_EPOCH = 172
EXPECTED_SEED = 5101
EXPECTED_MODE = "residual"
METRIC_RTOL = 2.0e-6
METRIC_ATOL = 2.0e-8


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        action="append",
        choices=TRAJECTORY_INDICES,
        type=int,
        help=(
            "Approved trajectory index to export; repeat for both. "
            "Defaults to trajectories 0 and 1."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device ('auto', 'cpu', or an explicit CUDA device).",
    )
    parser.add_argument(
        "--register-artifacts",
        action="store_true",
        help="Append/update the two bundles in the artifact manifest and checksums.",
    )
    return parser


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a compressed NPZ with fixed member order and ZIP metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".npz", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for name, value in sorted(arrays.items()):
                buffer = io.BytesIO()
                np.save(buffer, value, allow_pickle=False)
                member = zipfile.ZipInfo(
                    filename=f"{name}.npy",
                    date_time=(1980, 1, 1, 0, 0, 0),
                )
                member.compress_type = zipfile.ZIP_DEFLATED
                member.external_attr = 0o600 << 16
                archive.writestr(member, buffer.getvalue(), compresslevel=9)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".json", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_computed_metrics(
    canonical: pd.Series,
    *,
    computed: dict[str, float],
    validation_category: str,
) -> dict[str, dict[str, Any]]:
    """Validate computed values and return audit-ready comparisons."""
    comparison: dict[str, dict[str, Any]] = {}
    for name, value in computed.items():
        expected = float(canonical[name])
        difference = abs(value - expected)
        allowed = METRIC_ATOL + METRIC_RTOL * abs(expected)
        if difference > allowed:
            raise ValueError(
                f"Trajectory {int(canonical['trajectory_index'])} {name} differs "
                f"from canonical CSV: computed={value:.17g}, "
                f"canonical={expected:.17g}, abs_diff={difference:.3g}, "
                f"allowed={allowed:.3g}."
            )
        rounded_equal = format(value, ".6g") == format(expected, ".6g")
        comparison[name] = {
            "absolute_difference": difference,
            "allowed_difference": allowed,
            "canonical": expected,
            "computed": value,
            "rounded_6_significant_equal": rounded_equal,
            "validation_category": validation_category,
        }
        if not rounded_equal:
            raise ValueError(f"Report-rounded value changed for {name}.")
    return comparison


def _validate_error_metrics(
    canonical: pd.Series,
    *,
    relative_l2: np.ndarray,
    mse: np.ndarray,
) -> dict[str, dict[str, Any]]:
    computed = {
        "model_relative_l2_initial": float(relative_l2[0]),
        "model_relative_l2_final": float(relative_l2[-1]),
        "model_relative_l2_mean": float(np.mean(relative_l2)),
        "model_relative_l2_max": float(np.max(relative_l2)),
        "model_mse_initial": float(mse[0]),
        "model_mse_final": float(mse[-1]),
        "model_mse_mean": float(np.mean(mse)),
        "model_mse_max": float(np.max(mse)),
    }
    return _validate_computed_metrics(
        canonical,
        computed=computed,
        validation_category="error",
    )


def _validate_physical_metrics(
    canonical: pd.Series,
    *,
    reference_energy: np.ndarray,
    prediction_energy: np.ndarray,
    reference_mass: np.ndarray,
    prediction_mass: np.ndarray,
) -> dict[str, dict[str, Any]]:
    computed = {
        "reference_energy_initial": float(reference_energy[0]),
        "reference_energy_final": float(reference_energy[-1]),
        "reference_max_energy_increase": max_energy_increase(reference_energy),
        "prediction_energy_initial": float(prediction_energy[0]),
        "prediction_energy_final": float(prediction_energy[-1]),
        "prediction_max_energy_increase": max_energy_increase(prediction_energy),
        "reference_mass_initial": float(reference_mass[0]),
        "reference_mass_final": float(reference_mass[-1]),
        "reference_max_abs_mass_drift": float(
            np.max(np.abs(reference_mass - reference_mass[0]))
        ),
        "prediction_mass_initial": float(prediction_mass[0]),
        "prediction_mass_final": float(prediction_mass[-1]),
        "prediction_max_abs_mass_drift": float(
            np.max(np.abs(prediction_mass - prediction_mass[0]))
        ),
    }
    return _validate_computed_metrics(
        canonical,
        computed=computed,
        validation_category="physical",
    )


def _artifact_row(
    *,
    root: Path,
    npz_path: Path,
    json_path: Path,
    trajectory_index: int,
) -> dict[str, str]:
    relative_npz = npz_path.relative_to(root).as_posix()
    relative_json = json_path.relative_to(root).as_posix()
    return {
        "artifact_id": (
            "rollout-report-export-allen-cahn-" f"trajectory-{trajectory_index:03d}"
        ),
        "artifact_type": "rollout",
        "path": relative_npz,
        "equation": "allen_cahn",
        "study_id": "reported_baselines",
        "method": "residual_fno",
        "seed": str(EXPECTED_SEED),
        "evaluation_set": "ood_initial_conditions",
        "role": "report_rendering_source",
        "canonical_status": "derived",
        "source_config": SOURCE_CONFIG.as_posix(),
        "resolved_config": (
            CHECKPOINT.parent / "training_config_resolved.json"
        ).as_posix(),
        "completion_marker": relative_json,
        "size_bytes": str(npz_path.stat().st_size),
        "sha256": sha256_file(npz_path),
        "storage_backend": "ordinary_git",
        "report_relevance": "report_rendering_source",
        "notes": (
            "Deterministic report-only export; scalar rollout metrics validated "
            f"against {CANONICAL_METRICS.as_posix()}."
        ),
    }


def _register(
    root: Path,
    bundles: list[tuple[Path, Path, int]],
) -> None:
    manifest_path = root / "artifacts/manifest.csv"
    updated_ids = {
        "rollout-report-export-allen-cahn-" f"trajectory-{index:03d}"
        for _, _, index in bundles
    }
    rows = [
        row
        for row in load_manifest(manifest_path)
        if row["artifact_id"] not in updated_ids
    ]
    rows.extend(
        _artifact_row(
            root=root,
            npz_path=npz_path,
            json_path=json_path,
            trajectory_index=index,
        )
        for npz_path, json_path, index in bundles
    )
    rows = sorted(rows, key=lambda row: (row["artifact_type"], row["path"]))
    if any(tuple(row) != MANIFEST_FIELDS for row in rows):
        raise ValueError("Artifact registration row does not match manifest schema.")
    write_manifest(rows, manifest_path)
    write_checksums(DEFAULT_PATHS)


def main() -> None:
    args = _parser().parse_args()
    trajectory_indices = tuple(
        TRAJECTORY_INDICES
        if args.trajectory is None
        else dict.fromkeys(args.trajectory)
    )
    if len(trajectory_indices) != len(
        TRAJECTORY_INDICES if args.trajectory is None else args.trajectory
    ):
        raise ValueError("Each approved trajectory may be requested only once.")
    device = resolve_device(args.device)
    paths = ReportPaths.discover()
    root = paths.root
    dataset_path = root / DATASET
    checkpoint_path = root / CHECKPOINT
    canonical_path = root / CANONICAL_METRICS
    dataset = load_trajectory_dataset(dataset_path)
    model, checkpoint = load_fno_checkpoint(
        checkpoint_path,
        device=device,
    )
    metadata = checkpoint_metadata(checkpoint)
    seed = int(checkpoint["training_config"]["seed"])
    epoch = int(checkpoint["epoch"])
    mode = resolve_checkpoint_prediction_mode(checkpoint)
    if epoch != EXPECTED_EPOCH or seed != EXPECTED_SEED or mode != EXPECTED_MODE:
        raise ValueError(
            "Frozen checkpoint identity mismatch: "
            f"epoch={epoch}, seed={seed}, prediction_mode={mode!r}."
        )
    if dataset.equation != "allen_cahn":
        raise ValueError(f"Expected Allen--Cahn dataset, found {dataset.equation!r}.")

    canonical = pd.read_csv(canonical_path)
    grid = PeriodicGrid1D(
        n=int(dataset.metadata["grid"]["n"]),
        length=float(dataset.metadata["grid"]["length"]),
    )
    one_step = build_one_step_config(dict(metadata.one_step))
    bundles: list[tuple[Path, Path, int]] = []
    export_manifest: list[dict[str, Any]] = []

    for trajectory_index in trajectory_indices:
        row = select_unique(
            canonical,
            {"trajectory_index": trajectory_index},
            source=CANONICAL_METRICS.as_posix(),
        )
        result = rollout_on_trajectory(
            model=model,
            dataset=dataset,
            trajectory_index=trajectory_index,
            config=one_step,
            device=device,
            prediction_mode=mode,
            mass_projection=False,
        )
        relative_l2 = relative_l2_error_over_time(result.prediction, result.reference)
        mse = mse_over_time(result.prediction, result.reference)
        params = PhaseFieldParams(
            epsilon=result.epsilon,
            mobility=result.mobility,
        )
        reference_energy = phase_field_energy(
            result.reference, grid=grid, params=params, axis=-1
        )
        prediction_energy = phase_field_energy(
            result.prediction, grid=grid, params=params, axis=-1
        )
        reference_mass = mass(result.reference, grid=grid, axis=-1)
        prediction_mass = mass(result.prediction, grid=grid, axis=-1)
        error_comparison = _validate_error_metrics(
            row,
            relative_l2=relative_l2,
            mse=mse,
        )
        physical_comparison = _validate_physical_metrics(
            row,
            reference_energy=reference_energy,
            prediction_energy=prediction_energy,
            reference_mass=reference_mass,
            prediction_mass=prediction_mass,
        )
        comparison = {**error_comparison, **physical_comparison}
        signed_error = result.prediction - result.reference
        arrays = {
            "reference": result.reference,
            "prediction": result.prediction,
            "signed_error": signed_error,
            "absolute_error": np.abs(signed_error),
            "relative_l2": relative_l2,
            "mse": mse,
            "reference_energy": reference_energy,
            "prediction_energy": prediction_energy,
            "reference_mass": reference_mass,
            "prediction_mass": prediction_mass,
            "x": result.x,
            "t": result.t,
            "epsilon": np.asarray(result.epsilon, dtype=np.float64),
            "mobility": np.asarray(result.mobility, dtype=np.float64),
            "trajectory_index": np.asarray(trajectory_index, dtype=np.int64),
        }
        stem = f"trajectory_{trajectory_index:03d}"
        npz_path = paths.report_exports / f"{stem}.npz"
        json_path = paths.report_exports / f"{stem}.json"
        _atomic_npz(npz_path, arrays)
        payload = {
            "arrays": {
                name: {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                }
                for name, value in sorted(arrays.items())
            },
            "canonical_metrics_path": CANONICAL_METRICS.as_posix(),
            "checkpoint_epoch": epoch,
            "checkpoint_path": CHECKPOINT.as_posix(),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "dataset_path": DATASET.as_posix(),
            "dataset_sha256": sha256_file(dataset_path),
            "device": str(device),
            "epsilon": result.epsilon,
            "mass_projection": False,
            "metric_comparison": comparison,
            "metric_tolerance": {"absolute": METRIC_ATOL, "relative": METRIC_RTOL},
            "mobility": result.mobility,
            "prediction_mode": mode,
            "purpose": "deterministic report rendering only",
            "seed": seed,
            "trajectory_index": trajectory_index,
        }
        _atomic_json(json_path, payload)
        bundles.append((npz_path, json_path, trajectory_index))
        export_manifest.append(
            {
                "json_path": json_path.relative_to(root).as_posix(),
                "json_sha256": sha256_file(json_path),
                "npz_path": npz_path.relative_to(root).as_posix(),
                "npz_sha256": sha256_file(npz_path),
                "trajectory_index": trajectory_index,
            }
        )
        print(f"Exported {npz_path.relative_to(root)}")

    _atomic_json(
        paths.report_exports / "export_manifest.json",
        {
            "bundles": export_manifest,
            "indices": list(trajectory_indices),
            "model_inference": True,
            "scope": "report-only Allen--Cahn OOD-IC rendering arrays",
        },
    )
    if args.register_artifacts:
        _register(root, bundles)
        print("Updated artifacts/manifest.csv and artifacts/checksums.sha256")
    else:
        print("Artifact registration skipped; pass --register-artifacts to update it.")


if __name__ == "__main__":
    main()
