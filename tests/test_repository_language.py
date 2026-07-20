"""Keep internal project labels out of active repository text."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL_TEXT_SUFFIXES = {".json", ".md", ".py", ".sh", ".toml", ".yaml", ".yml"}
MAX_TEXT_SIZE = 1_000_000
FORBIDDEN = re.compile(
    r"Phase "
    r"[ABC123]|Phase "
    r"2D|Phase "
    r"3C|PHASE"
    r"_|"
    r'"pha'
    r'se"\s*:|^\s*pha'
    r"se\s*:|Fixed Ablation "
    r"[1-7]|Tier "
    r"[AB]",
    flags=re.MULTILINE,
)


def _active_files() -> list[Path]:
    paths: list[Path] = []
    for root_name in ("src", "scripts", "configs"):
        root = REPO_ROOT / root_name
        paths.extend(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix in SMALL_TEXT_SUFFIXES
            and path.stat().st_size <= MAX_TEXT_SIZE
        )

    paths.extend(
        [
            REPO_ROOT / "README.md",
            REPO_ROOT / "results" / "README.md",
            REPO_ROOT / "docs" / "naming.md",
            REPO_ROOT / "docs" / "studies.md",
            REPO_ROOT / "docs" / "reproduction.md",
        ]
    )
    return sorted(set(paths))


def test_active_text_uses_stable_research_language() -> None:
    failures: list[str] = []
    audit_script = REPO_ROOT / "scripts" / "audit_repository.py"

    for path in _active_files():
        if path == audit_script or "docs/repository_audit" in path.as_posix():
            continue
        text = path.read_text(encoding="utf-8")
        for match in FORBIDDEN.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            failures.append(f"{path.relative_to(REPO_ROOT)}:{line}: {match.group(0)}")

    assert not failures, "Obsolete active language:\n" + "\n".join(failures)


def test_curated_documentation_links_resolve() -> None:
    documents = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "configs" / "README.md",
        REPO_ROOT / "configs" / "studies" / "README.md",
        REPO_ROOT / "results" / "README.md",
        REPO_ROOT / "docs" / "naming.md",
        REPO_ROOT / "docs" / "studies.md",
        REPO_ROOT / "docs" / "reproduction.md",
    ]
    broken: list[str] = []

    for document in documents:
        text = document.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^]]+\]\(([^)]+)\)", text):
            target = match.group(1).split("#", maxsplit=1)[0]
            if not target or "://" in target:
                continue
            resolved = (document.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{document.relative_to(REPO_ROOT)} -> {target}")

    assert not broken, "Broken documentation links:\n" + "\n".join(broken)
