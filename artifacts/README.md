# Experiment artifacts

`artifacts/` contains operational, provenance-bearing experiment material that
can be consumed by training and evaluation workflows:

- `datasets/` contains the 24 trajectory datasets (`.npz`);
- `checkpoints/` contains best and last neural-model checkpoints (`.pt`) plus
  their training histories, metrics, and resolved configurations;
- `rollouts/` contains raw per-run rollout diagnostics, with each completed run
  identified by `rollout_summary.json`. The narrowly scoped
  `rollouts/report_exports/` subtree contains derived arrays used only to
  reconstruct approved report figures; those arrays do not replace canonical
  scalar rollout evidence.

All material remains tracked in ordinary Git. Git LFS is not active, and no Git
history rewrite has been performed. Storage optimization is deferred to a later
pass.

`best_model.pt` records the checkpoint selected by validation performance;
`last_model.pt` records the final training state. Both are retained because they
have different provenance roles. Historical `training_config_resolved.json` and
`rollout_summary.json` files are frozen records: path strings inside them may
refer to their original pre-migration locations. Resolve those locations using
[`docs/path_migration.csv`](../docs/path_migration.csv).

[`manifest.csv`](manifest.csv) inventories each dataset, checkpoint, and
completed rollout root. [`checksums.sha256`](checksums.sha256) hashes every file
below `artifacts/` except the checksum file itself, which cannot contain its own
stable digest. Verify the inventory without loading arrays or checkpoints:

```bash
python scripts/artifacts.py list --type dataset
python scripts/artifacts.py verify
python scripts/artifacts.py verify --hash
```

For lightweight inspection, read the CSV manifest, resolved JSON metadata, and
rollout summaries. The verifier treats `.npz` and `.pt` payloads as opaque byte
streams and never deserializes them.
