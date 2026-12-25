# Scientific evidence

[manifest.csv](manifest.csv) identifies 24 datasets, 176 checkpoints and
368 rollout entries. The latter comprise 366 run directories and two
trajectory arrays for Figures 2 and 7. [checksums.sha256](checksums.sha256)
covers the files at their original paths, including external files.
Checks read opaque bytes without loading models.

## Inspect a checkout

Run from the repository root after installation.

```bash
python scripts/artifacts.py list --type dataset
python scripts/artifacts.py verify --scope git --hash
```

The list reports storage policy and local presence. Only verification with
`--hash` authenticates the bytes against the inventory. Missing Git files,
size mismatches and unexpected files fail verification. A present external
file is checked even in Git scope. The active inventory has three backends.

| Backend | Entries | Contents |
|---|---:|---|
| ordinary_git | 370 | All rollout entries, the Allen-Cahn shifted initial-condition dataset and the reported residual model's best weights |
| scientific_archive | 170 | 17 datasets, 76 best and 77 last checkpoints for the main experiments |
| private_backup | 28 | Six development datasets and 11 pairs of development, smoke or superseded weights |

The report loader checks the source hashes of the two Git binaries before
using the small trajectory arrays. Training histories, evaluation records,
resolved configurations and all scalar rollout evidence remain in Git.

## Restore the scientific archive

The Zenodo DOI for the v1.0.0 scientific archive is
[10.5281/zenodo.25378186](https://doi.org/10.5281/zenodo.25378186).

The archive includes the [phasefield-fno](https://github.com/Bjoggih24/phasefield-fno)
source revision recorded in `SOURCE_COMMIT`. Extract `phasefield-fno-v1.0.0.zip`
separately from the checkout. Pass the folder containing `inventory.csv` and
`artifacts/` to the restore command.

```bash
python scripts/artifacts.py restore /path/to/evidence
python scripts/artifacts.py verify --hash
```

Restore copies only declared payloads, checks sizes and SHA-256 before
installation and refuses to replace conflicting files. A failed transfer
can be resumed with the same command. The checkout's inventory is authoritative.
Default verification requires all public evidence. A Git-only checkout will
fail this check until restored. A full historical recovery also requires the
private files. Use `restore /path/to/frozen --include-private` and
`verify --scope all --hash` for that case.

Best weights were selected by validation. Last weights support checkpoint
comparisons. The historical Allen-Cahn direct smoke run is incomplete and
contributes no report estimate. Historical metadata can contain earlier
paths. See the [reproduction guide](../docs/reproduction.md).
