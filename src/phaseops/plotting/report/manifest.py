"""Machine-readable provenance manifests for report assets."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
import numpy
import pandas

from phaseops.plotting.report.style import STYLE_VERSION

MANIFEST_SCHEMA_VERSION = "1.1"
ASSET_VERSION = "1"


def sha256(path: str | Path) -> str:
    """Return one file's SHA-256 digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    """Return the observed commit without mutating Git state."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        return "unavailable"
    return result.stdout.strip()


def build_manifest_entry(
    *,
    root: Path,
    asset_id: str,
    sources: tuple[Path, ...],
    code_sources: tuple[Path, ...],
    outputs: tuple[Path, ...],
    selectors: dict[str, Any],
    aggregation: str,
    uncertainty: str,
    scale: str,
    variant: str,
    command: str,
    title: str,
    message: str,
    dimensions_inches: tuple[float, float] | None,
    dpi: float | None,
    warnings: tuple[str, ...] = (),
    qualifications: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Create one sorted, portable manifest entry."""
    return {
        "asset_id": asset_id,
        "asset_version": ASSET_VERSION,
        "aggregation": aggregation,
        "command": command,
        "code_sources": [
            {"path": str(path.relative_to(root)), "sha256": sha256(path)}
            for path in sorted(set(code_sources))
        ],
        "dimensions_inches": (
            [round(value, 6) for value in dimensions_inches]
            if dimensions_inches is not None
            else None
        ),
        "dpi": dpi,
        "message": message,
        "outputs": [
            {"path": str(path.relative_to(root)), "sha256": sha256(path)}
            for path in sorted(outputs)
        ],
        "scale": scale,
        "selectors": selectors,
        "sources": [
            {"path": str(path.relative_to(root)), "sha256": sha256(path)}
            for path in sorted(sources)
        ],
        "style_version": STYLE_VERSION,
        "title": title,
        "uncertainty": uncertainty,
        "variant": variant,
        "warnings": list(warnings),
        "qualifications": list(qualifications),
    }


def write_figure_manifest(
    path: Path,
    *,
    root: Path,
    entries: list[dict[str, Any]],
    external_tools: dict[str, str] | None = None,
) -> None:
    """Write the deterministic top-level figure manifest."""
    build_head_commit = git_commit(root)
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "command_scope": "rendering only; model inference is a separate explicit CLI",
        "build_head_commit": build_head_commit,
        # Backward-compatible alias. This is the build-time HEAD, not a
        # self-reference to a future commit containing the generated files.
        "git_commit": build_head_commit,
        "assets": sorted(entries, key=lambda item: item["asset_id"]),
        "external_tools": dict(sorted((external_tools or {}).items())),
        "versions": {
            "matplotlib": matplotlib.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "python": platform.python_version(),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
