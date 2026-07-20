"""Stable repository paths for active PhaseOps code."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Top-level paths derived from one repository root."""

    repo_root: Path
    configs_root: Path
    artifacts_root: Path
    results_root: Path
    report_root: Path

    @classmethod
    def from_repo_root(cls, repo_root: str | Path) -> ProjectPaths:
        """Build normalized top-level paths without creating directories."""
        root = Path(repo_root).expanduser().resolve()
        return cls(
            repo_root=root,
            configs_root=root / "configs",
            artifacts_root=root / "artifacts",
            results_root=root / "results",
            report_root=root / "report",
        )


DEFAULT_PATHS = ProjectPaths.from_repo_root(Path(__file__).resolve().parents[2])
