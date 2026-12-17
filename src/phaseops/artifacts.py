"""Artifact inventory and integrity helpers.

The verifier treats datasets and checkpoints as opaque files. It never imports
PyTorch or NumPy and never deserializes scientific payloads.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from phaseops.config import load_yaml_mapping
from phaseops.paths import DEFAULT_PATHS, ProjectPaths

BACKENDS = {
    "ordinary_git": "git",
    "scientific_archive": "public",
    "private_backup": "all",
}
SCOPES = ("git", "public", "all")

MANIFEST_FIELDS = (
    "artifact_id",
    "artifact_type",
    "path",
    "equation",
    "study_id",
    "method",
    "seed",
    "evaluation_set",
    "role",
    "canonical_status",
    "source_config",
    "resolved_config",
    "completion_marker",
    "size_bytes",
    "sha256",
    "storage_backend",
    "report_relevance",
    "notes",
)


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file as opaque bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path | None = None) -> list[dict[str, str]]:
    """Read and validate inventory identities, paths and payload metadata."""
    manifest_path = path or DEFAULT_PATHS.artifacts_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError(f"Unexpected artifact manifest schema: {manifest_path}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError("Empty or incomplete artifact inventory")
    for key in ("artifact_id", "path"):
        values = {row[key] for row in rows}
        if "" in values or len(values) != len(rows):
            raise ValueError(f"Missing or duplicate {key}")
    for row in rows:
        kind = row["artifact_type"]
        backend = row["storage_backend"]
        if backend not in BACKENDS or kind not in {"checkpoint", "dataset", "rollout"}:
            raise ValueError(f"Invalid type or storage backend: {kind}, {backend}")
        for key in ("path", "completion_marker"):
            path = Path(row[key])
            if (
                path.parts[:2] != ("artifacts", kind + "s")
                or ".." in path.parts
                or path.as_posix() != row[key]
                or chr(92) in row[key]
            ):
                raise ValueError(f"Unsafe {key}: {path}")
        if not row["size_bytes"].isdecimal() or int(row["size_bytes"]) <= 0:
            raise ValueError("Invalid payload size")
        if kind == "rollout":
            if backend != "ordinary_git":
                raise ValueError("Rollout must be in Git")
        elif (
            row["path"] != row["completion_marker"]
            or not row["path"].endswith(".pt" if kind == "checkpoint" else ".npz")
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
        ):
            raise ValueError(f"Invalid payload metadata: {row['path']}")
    return rows


def _relative(path: Path, repo_root: Path) -> str:
    return path.relative_to(repo_root).as_posix()


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _rollout_method(path: Path) -> str:
    parts = path.parts
    value = path.as_posix()
    if "/reported/" in value or "/seed_sensitivity/" in value:
        return "residual_fno"
    if "/mass_projection/" in value:
        return "mass_projection"
    if "/mean_free_residual/" in value:
        return "mean_free_residual"
    prefixes = (
        "support_s",
        "gradient_",
        "pde_",
        "short_rollout_k",
        "same_ic_",
        "wide_ic_",
        "original_k",
        "lambda_",
    )
    candidates = [part for part in parts if part.startswith(prefixes)]
    return candidates[-1] if candidates else path.name


def _path_metadata(path: Path, artifact_type: str) -> tuple[str, str, str, str]:
    parts = path.parts
    equation = next(
        (name for name in ("allen_cahn", "cahn_hilliard") if name in parts), ""
    )
    seed_match = next(
        (match for part in parts if (match := re.search(r"seed(\d+)", part))),
        None,
    )
    seed = seed_match.group(1) if seed_match else ""
    evaluation_set = (
        path.name
        if path.name in {"id", "own_id", "reported_id"}
        or path.name.startswith("ood_")
        or path.name.startswith("shell_")
        else ""
    )
    if artifact_type == "dataset":
        method = path.stem
    elif artifact_type == "checkpoint":
        method = (
            path.parent.parent.name
            if path.parent.name.startswith("seed")
            else path.parent.name
        )
    else:
        method = _rollout_method(path)
    return equation, seed, evaluation_set, method


def _study_id(path: Path) -> str:
    value = path.as_posix()
    mappings = (
        ("support_ladder", "support_ladder"),
        ("combined", "allen_cahn_combinations"),
        ("training_support", "allen_cahn_training_support"),
        ("gradient_loss", "allen_cahn_regularization"),
        ("pde_residual", "allen_cahn_regularization"),
        ("short_rollout", "allen_cahn_short_rollout"),
        ("mass_projection", "cahn_hilliard_structure_preservation"),
        ("mass_penalty", "cahn_hilliard_structure_preservation"),
        ("mean_free_residual", "cahn_hilliard_structure_preservation"),
        ("seed_sensitivity", "seed_sensitivity"),
        ("reported", "reported_baselines"),
        ("ood", "reported_baselines"),
        ("development", "development"),
    )
    return next((study for token, study in mappings if token in value), "")


def _status(path: Path) -> tuple[str, str]:
    parts = set(path.parts)
    if "development" in parts:
        return "development", "none"
    if "legacy" in parts:
        return "legacy", "supporting_evidence"
    if "reported" in parts:
        return "canonical", "reported"
    return "supporting", "study_evidence"


def _config_output_index(paths: ProjectPaths) -> dict[str, str]:
    indexed: dict[str, list[str]] = {}
    for config_path in sorted(paths.configs_root.rglob("*.yaml")):
        try:
            payload = load_yaml_mapping(config_path)
        except ValueError:
            continue
        for key in ("output_path", "output_dir"):
            value = payload.get(key)
            if isinstance(value, str):
                indexed.setdefault(value.rstrip("/"), []).append(
                    _relative(config_path, paths.repo_root)
                )
    return {key: sorted(values)[0] for key, values in indexed.items()}


def _source_config(
    artifact_type: str,
    path: Path,
    paths: ProjectPaths,
    config_index: Mapping[str, str],
) -> str:
    relative = _relative(path, paths.repo_root)
    if artifact_type == "dataset":
        key = relative
    elif artifact_type == "checkpoint":
        key = _relative(path.parent, paths.repo_root)
    else:
        key = relative
    return config_index.get(key, "")


def _base_row(
    artifact_type: str,
    path: Path,
    paths: ProjectPaths,
    config_index: Mapping[str, str],
) -> dict[str, str]:
    relative = _relative(path, paths.repo_root)
    equation, seed, evaluation_set, method = _path_metadata(path, artifact_type)
    canonical_status, report_relevance = _status(path)
    return {
        "artifact_id": f"{artifact_type}-{_slug(relative)}",
        "artifact_type": artifact_type,
        "path": relative,
        "equation": equation,
        "study_id": _study_id(path),
        "method": method,
        "seed": seed,
        "evaluation_set": evaluation_set,
        "role": "",
        "canonical_status": canonical_status,
        "source_config": _source_config(artifact_type, path, paths, config_index),
        "resolved_config": "",
        "completion_marker": relative,
        "size_bytes": str(
            _directory_size(path) if path.is_dir() else path.stat().st_size
        ),
        "sha256": "" if path.is_dir() else sha256_file(path),
        "storage_backend": "ordinary_git",
        "report_relevance": report_relevance,
        "notes": "",
    }


def discover_artifacts(paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, str]]:
    """Build deterministic rows for datasets, checkpoints, and rollout roots."""
    config_index = _config_output_index(paths)
    rows: list[dict[str, str]] = []

    for path in sorted((paths.artifacts_root / "datasets").rglob("*.npz")):
        row = _base_row("dataset", path, paths, config_index)
        row["role"] = "trajectory_dataset"
        rows.append(row)

    for path in sorted((paths.artifacts_root / "checkpoints").rglob("*.pt")):
        row = _base_row("checkpoint", path, paths, config_index)
        row["role"] = (
            "best_checkpoint" if path.name == "best_model.pt" else "last_checkpoint"
        )
        resolved = path.parent / "training_config_resolved.json"
        if resolved.is_file():
            row["resolved_config"] = _relative(resolved, paths.repo_root)
        rows.append(row)

    for marker in sorted(
        (paths.artifacts_root / "rollouts").rglob("rollout_summary.json")
    ):
        root = marker.parent
        row = _base_row("rollout", root, paths, config_index)
        row["role"] = "raw_rollout"
        row["completion_marker"] = _relative(marker, paths.repo_root)
        row["size_bytes"] = str(_directory_size(root))
        row["sha256"] = ""
        row["notes"] = f"completion_marker_sha256={sha256_file(marker)}"
        rows.append(row)

    for path in sorted(
        (paths.artifacts_root / "rollouts" / "report_exports").rglob("*.npz")
    ):
        marker = path.with_suffix(".json")
        row = _base_row("rollout", path, paths, config_index)
        index = int(path.stem.removeprefix("trajectory_"))
        row.update(
            {
                "artifact_id": (
                    "rollout-report-export-allen-cahn-" f"trajectory-{index:03d}"
                ),
                "study_id": "reported_baselines",
                "method": "residual_fno",
                "seed": "5101",
                "evaluation_set": "ood_initial_conditions",
                "role": "report_rendering_source",
                "canonical_status": "derived",
                "source_config": (
                    "configs/evaluation/seed_sensitivity/allen_cahn/"
                    "seed5101/ood_initial_conditions.yaml"
                ),
                "resolved_config": (
                    "artifacts/checkpoints/reported/allen_cahn/residual_fno/"
                    "training_config_resolved.json"
                ),
                "completion_marker": _relative(marker, paths.repo_root),
                "report_relevance": "report_rendering_source",
                "notes": (
                    "Deterministic report-only export; scalar rollout metrics "
                    "validated against artifacts/rollouts/reported/allen_cahn/"
                    "ood_initial_conditions/rollout_metrics.csv."
                ),
            }
        )
        rows.append(row)

    return sorted(rows, key=lambda row: (row["artifact_type"], row["path"]))


def write_manifest(rows: Iterable[Mapping[str, str]], path: Path | None = None) -> None:
    """Write manifest rows with a stable schema and line ending."""
    manifest_path = path or DEFAULT_PATHS.artifacts_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_checksums(paths: ProjectPaths = DEFAULT_PATHS) -> int:
    """Write checksums for artifact files, excluding the checksum file itself."""
    checksum_path = paths.artifacts_root / "checksums.sha256"
    files = sorted(
        path
        for path in paths.artifacts_root.rglob("*")
        if path.is_file() and path != checksum_path
    )
    entries = {_relative(path, paths.repo_root): sha256_file(path) for path in files}
    for row in load_manifest(paths.artifacts_root / "manifest.csv"):
        if row["storage_backend"] != "ordinary_git":
            if entries.get(row["path"], row["sha256"]) != row["sha256"]:
                raise ValueError(f"Changed external artifact: {row['path']}")
            entries[row["path"]] = row["sha256"]
    lines = [f"{digest}  {name}" for name, digest in sorted(entries.items())]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _load_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        try:
            digest, relative = line.split("  ", 1)
        except ValueError as error:
            raise ValueError(
                f"Malformed checksum line {line_number}: {path}"
            ) from error
        if relative in checksums or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid or duplicate checksum at line {line_number}")
        checksums[relative] = digest
    return checksums


def _payload(root: Path, row: Mapping[str, str]) -> Path:
    relative = Path(row["path"])
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.parts[:2]
        not in {("artifacts", "datasets"), ("artifacts", "checkpoints")}
        or relative.suffix not in {".pt", ".npz"}
    ):
        raise ValueError(f"Unsafe payload path: {relative}")
    path = root.resolve() / relative
    if path.resolve() != path:
        raise ValueError(f"Refusing a symbolic link: {relative}")
    return path


def restore_archive(
    source: Path, *, paths: ProjectPaths = DEFAULT_PATHS, include_private: bool = False
) -> int:
    """Copy verified, missing payloads from a directory. Never replace a file."""
    rows = load_manifest(paths.artifacts_root / "manifest.csv")
    expected = _load_checksums(paths.artifacts_root / "checksums.sha256")
    if not include_private:
        inventory = load_manifest(source / "inventory.csv")
        public = [row for row in rows if row["storage_backend"] == "scientific_archive"]
        if {r["path"]: r for r in inventory} != {r["path"]: r for r in public}:
            raise ValueError("Archive inventory differs from the checkout")
    copied = 0
    for row in rows:
        backend = row["storage_backend"]
        if backend != "scientific_archive" and not (
            include_private and backend == "private_backup"
        ):
            continue
        target = _payload(paths.repo_root, row)
        digest = row["sha256"]
        if expected.get(row["path"]) != digest:
            raise ValueError(f"Conflicting hashes: {target}")
        if target.exists():
            if (
                not target.is_file()
                or target.stat().st_size != int(row["size_bytes"])
                or sha256_file(target) != digest
            ):
                raise ValueError(
                    f"Corrupt local artifact, refusing overwrite: {target}"
                )
            continue
        origin = _payload(source, row)
        if not origin.is_file():
            raise FileNotFoundError(f"Missing archive file: {origin}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
            with origin.open("rb") as handle:
                shutil.copyfileobj(handle, tmp)
            tmp.flush()
            if (
                tmp.tell() != int(row["size_bytes"])
                or sha256_file(Path(tmp.name)) != digest
            ):
                raise ValueError(f"Corrupt archive file: {origin}")
            os.link(tmp.name, target)
        copied += 1
    return copied


def verify_manifest(
    *,
    paths: ProjectPaths = DEFAULT_PATHS,
    hash_contents: bool = False,
    scope: str = "public",
) -> tuple[list[str], dict[str, int]]:
    """Check manifest existence/sizes and, optionally, opaque byte hashes."""
    rows = load_manifest(paths.artifacts_root / "manifest.csv")
    errors: list[str] = []
    counts: dict[str, int] = {}
    if scope not in SCOPES:
        raise ValueError(f"Unknown verification scope: {scope}")

    expected = _load_checksums(paths.artifacts_root / "checksums.sha256")
    absent = set()
    for row in rows:
        artifact_type = row["artifact_type"]
        artifact_path = paths.repo_root / row["path"]
        backend = row["storage_backend"]
        if artifact_type in {"dataset", "checkpoint"}:
            artifact_path = _payload(paths.repo_root, row)
            if expected.get(row["path"]) != row["sha256"]:
                errors.append(f"inconsistent hash: {row['path']}")
        elif row["sha256"]:
            if expected.get(row["path"]) != row["sha256"]:
                errors.append(f"inconsistent rendering source: {row['path']}")
        elif row["notes"] != "completion_marker_sha256=" + expected.get(
            row["completion_marker"], "missing"
        ):
            errors.append(f"inconsistent completion marker: {row['path']}")
        if not artifact_path.exists() and backend != "ordinary_git":
            absent.add(row["path"])
            if SCOPES.index(BACKENDS[backend]) <= SCOPES.index(scope):
                errors.append(f"missing required {backend} payload: {row['path']}")
            continue
        if not artifact_path.exists():
            errors.append(f"missing artifact: {row['path']}")
            continue
        counts[artifact_type] = counts.get(artifact_type, 0) + 1
        actual_size = (
            _directory_size(artifact_path)
            if artifact_path.is_dir()
            else artifact_path.stat().st_size
        )
        if actual_size != int(row["size_bytes"]):
            errors.append(f"size mismatch: {row['path']}")
        marker = paths.repo_root / row["completion_marker"]
        if not marker.is_file():
            errors.append(f"missing completion marker: {row['completion_marker']}")
        if (
            hash_contents
            and row["sha256"]
            and sha256_file(artifact_path) != row["sha256"]
        ):
            errors.append(f"hash mismatch: {row['path']}")

    checksum_path = paths.artifacts_root / "checksums.sha256"
    covered_files = {
        _relative(path, paths.repo_root)
        for path in paths.artifacts_root.rglob("*")
        if path.is_file() and path != checksum_path
    }
    if set(expected) != covered_files | absent:
        errors.append("checksum inventory does not match artifact files")
    if hash_contents:
        for relative, expected_hash in sorted(expected.items()):
            path = paths.repo_root / relative
            if relative in covered_files and sha256_file(path) != expected_hash:
                errors.append(f"checksum mismatch: {relative}")

    return errors, counts
