#!/usr/bin/env python3
"""List or verify the repository's opaque scientific artifacts."""

from __future__ import annotations

import argparse

from phaseops.artifacts import load_manifest, verify_manifest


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
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "list":
        rows = load_manifest()
        selected = [
            row
            for row in rows
            if args.type is None or row["artifact_type"] == args.type
        ]
        for row in selected:
            print(f"{row['artifact_id']}\t{row['path']}")
        print(f"{len(selected)} artifact(s)")
        return

    errors, counts = verify_manifest(hash_contents=args.hash)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    summary = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
    mode = "hashes" if args.hash else "existence and sizes"
    print(f"Verified {mode}: {summary}")


if __name__ == "__main__":
    main()
