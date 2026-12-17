"""Private checks for the original migration and all historical payloads."""

import csv
import hashlib
import io
import os
import subprocess
from pathlib import Path

from phaseops.artifacts import verify_manifest

FIXTURE = Path(__file__).with_name("fixtures") / "migration.csv"


def original_inventory(repo: Path) -> str:
    """Read the original ledger and hash both Git blobs for every move."""
    base = "aa7cd501d20c2172d8f227b1a0bea2ecc5cc220d"
    moved = "8b8c567fe4e2ec978c5d9e4d1df451d368a1e197"
    ledger = subprocess.check_output(
        ["git", "show", f"{moved}:docs/path_migration.csv"], cwd=repo, text=True
    )
    rows = list(csv.DictReader(io.StringIO(ledger)))
    assert len(rows) == 2089
    for key in ("old_path", "new_path"):
        assert len({row[key] for row in rows}) == len(rows)
    result = io.StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(["source_key", "destination", "sha256"])
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=repo,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as git:
        assert git.stdin and git.stdout
        for row in rows:
            dest = row["new_path"]
            for revision, name, key in [
                (base, row["old_path"], "sha256_before"),
                (moved, dest, "sha256_after"),
            ]:
                git.stdin.write(f"{revision}:{name}\n".encode())
                git.stdin.flush()
                _, kind, size = git.stdout.readline().split()
                assert kind == b"blob"
                digest = hashlib.sha256()
                remaining = int(size)
                while remaining:
                    chunk = git.stdout.read(min(remaining, 1048576))
                    assert chunk
                    digest.update(chunk)
                    remaining -= len(chunk)
                assert git.stdout.read(1) == b"\n"
                # The prose guide was edited in the migration commit after
                # the ledger was drawn up. Pin the actual committed text.
                if (
                    key == "sha256_after"
                    and dest == "results/failure_analysis/README.md"
                ):
                    assert digest.hexdigest() == (
                        "2ac4d77183a066abe290c6dd6ef08f4753a034497323e584b731c2f75da2bf80"
                    )
                else:
                    assert digest.hexdigest() == row[key], name
            if row["category"] != "active_config":
                assert row["byte_identical"] == "true"
                assert row["sha256_before"] == row["sha256_after"]
            writer.writerow(
                [
                    hashlib.sha256(row["old_path"].encode()).hexdigest(),
                    dest,
                    digest.hexdigest(),
                ]
            )
    return result.getvalue()


def test_original_migration():
    assert (
        original_inventory(Path(os.environ["PHASEOPS_HISTORY"])) == FIXTURE.read_text()
    )


def test_complete_inventory():
    errors, counts = verify_manifest(scope="all", hash_contents=True)
    assert not errors, errors
    assert counts == {"checkpoint": 176, "dataset": 24, "rollout": 368}
