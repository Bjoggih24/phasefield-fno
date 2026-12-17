"""Keep internal project labels out of active repository text."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL_TEXT_SUFFIXES = {".md", ".py", ".sh", ".toml", ".yaml", ".yml"}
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
FORBIDDEN_PATHS = re.compile(
    r"results/(?:data|models|evaluations/rollouts|analysis)"
    r"|training_data_audit"
    r"|/data_support/"
    r"|/tier_a/"
    r"|/tier_b/"
    r"|/formal_ladder/"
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

    paths.append(REPO_ROOT / "README.md")
    paths.extend((REPO_ROOT / "docs").rglob("*.md"))
    paths.extend((REPO_ROOT / "results").rglob("README.md"))
    return sorted(set(paths))


def test_active_text_uses_stable_research_language() -> None:
    failures: list[str] = []
    for path in _active_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for pattern in (FORBIDDEN, FORBIDDEN_PATHS):
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                failures.append(f"{relative}:{line}: {match.group(0)}")

    assert not failures, "Obsolete active language:\n" + "\n".join(failures)


def test_curated_documentation_links_resolve() -> None:
    documents = [
        *_active_files(),
        REPO_ROOT / "artifacts/README.md",
        REPO_ROOT / "scripts/README.md",
    ]
    documents = sorted({p for p in documents if p.suffix == ".md"})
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
