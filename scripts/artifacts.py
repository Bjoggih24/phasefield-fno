#!/usr/bin/env python3
"""List or verify the repository's opaque scientific artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from phaseops.artifacts import SCOPES, load_manifest, restore_archive, verify_manifest
from phaseops.paths import DEFAULT_PATHS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    list_parser = subparsers.add_parser("list", help="List manifest entries.")
    list_parser.add_argument(
        "--type", choices=("dataset", "checkpoint", "rollout"), default=None
    )
    verify_parser = subparsers.add_parser("verify", help="Verify artifact integrity.")
    verify_parser.add_argument(
        "--hash", action="store_true", help="Also hash every artifact file."
    )
    verify_parser.add_argument(
        "--scope",
        choices=SCOPES,
        default="public",
        help="Require Git files, public evidence (default), or all payloads.",
    )
    restore = subparsers.add_parser(
        "restore", help="Restore verified payloads from a local directory."
    )
    restore.add_argument("directory", type=Path)
    restore.add_argument(
        "--include-private",
        action="store_true",
        help="Use the complete historical backup.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    rows = load_manifest()
    if args.command == "restore":
        try:
            n = restore_archive(args.directory, include_private=args.include_private)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Restored {n} payload(s)")
        args.scope = "all" if args.include_private else "public"
        args.hash = True
    if args.command == "list":
        selected = [
            row
            for row in rows
            if args.type is None or row["artifact_type"] == args.type
        ]
        for row in selected:
            local = (DEFAULT_PATHS.repo_root / row["path"]).exists()
            state = (
                "local"
                if local
                else (
                    "missing"
                    if row["storage_backend"] == "ordinary_git"
                    else "archived"
                )
            )
            print(
                f"{row['artifact_id']}\t{row['path']}\t{row['storage_backend']}\t{state}"
            )
        print(f"{len(selected)} artifact(s)")
        return

    absent = Counter(
        row["storage_backend"]
        for row in rows
        if not (DEFAULT_PATHS.repo_root / row["path"]).exists()
    )
    print(f"Required scope: {args.scope}. Absent locally by backend: {dict(absent)}")
    errors, counts = verify_manifest(hash_contents=args.hash, scope=args.scope)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    summary = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
    mode = "hashes" if args.hash else "existence and sizes"
    print(f"Verified {mode}: {summary}")


if __name__ == "__main__":
    main()
