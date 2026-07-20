# Study manifests

These YAML files preserve experiment-level provenance. Ordinary generation,
training, and evaluation configs remain the source of truth for individual
runs; a study manifest defines relationships between runs. In particular, it
records runner metadata, method membership, comparison references, rollout
roots, explicit analysis commands, and canonical outputs that do not belong to
one run config.

The manifests use `schema_version: 1` and a controlled status vocabulary:
`complete`, `supporting`, `development`, or `archived`. They do not launch jobs
themselves. The read-only planner displays command order and completion state:

```bash
python scripts/study.py show support_ladder
python scripts/study.py plan support_ladder --section analysis
python scripts/study.py plan support_ladder --format json
```

There is deliberately no execution option.

## Manifest index

| Manifest | `study_id` | Scope |
|---|---|---|
| [reported_baselines.yaml](reported_baselines.yaml) | `reported_baselines` | Direct/Residual baselines and one-step evidence |
| [seed_sensitivity.yaml](seed_sensitivity.yaml) | `seed_sensitivity` | Effective three-seed ensembles for both equations |
| [allen_cahn_training_support.yaml](allen_cahn_training_support.yaml) | `allen_cahn_training_support` | Original, same-size-expanded, and widened support |
| [allen_cahn_regularization.yaml](allen_cahn_regularization.yaml) | `allen_cahn_regularization` | Gradient and PDE-residual studies |
| [allen_cahn_short_rollout.yaml](allen_cahn_short_rollout.yaml) | `allen_cahn_short_rollout` | K3 and K5 training objectives |
| [allen_cahn_combinations.yaml](allen_cahn_combinations.yaml) | `allen_cahn_combinations` | Primary and interaction combination candidates |
| [cahn_hilliard_structure.yaml](cahn_hilliard_structure.yaml) | `cahn_hilliard_structure_preservation` | Projection, mass penalty, and mean-free updates |
| [support_metric_selection.yaml](support_metric_selection.yaml) | `support_metric_selection` | Feature extraction through frozen metric |
| [support_ladder.yaml](support_ladder.yaml) | `support_ladder` | S0--S3, A0--A4, reliability, breakpoints, and synthesis |

`registry.yaml` is the authoritative file list. Every active manifest uses the
stable config, artifact, and curated-result hierarchy. Historical locations
are resolved through the [path-migration ledger](../../docs/path_migration.md),
not through aliases in active manifests.
