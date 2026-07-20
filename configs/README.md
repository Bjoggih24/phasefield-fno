# Configuration guide

## Configs are the source of truth

The executable YAML files in this directory are the source of truth for each
data-generation, model-training, and rollout-evaluation job. Higher-level study
manifests document relationships among those jobs without overriding them.

```text
configs/
  data/        Dataset generation
  training/    Model training
  evaluation/  Rollout evaluation
  studies/     Study provenance and comparison membership
```

## Generation configs

Generation configs define the equation, output dataset, random seed, periodic
grid, time discretization, physical parameters, initial-condition distribution,
and train/validation/test split. The generic generator validates the equation
declared by each config:

```bash
python scripts/generate_data.py \
  --config configs/data/allen_cahn/reported/mixture_large.yaml
python scripts/generate_data.py \
  --config configs/data/cahn_hilliard/reported/mixture_large.yaml
```

`reported/` holds canonical baseline data definitions, `ood/` the fixed stress
sets, `formal_ladder/` the S1--S3 supports and A0--A4 shells, and
`development/` small checks. Existing `training_data_audit/` path literals are
legacy locations for the training-support study.

## Training configs

Training configs name a dataset and output directory, then define the seed,
device, optimization, one-step channels, FNO architecture, prediction mode, and
loss weights. Standard supervised training uses:

```bash
python scripts/train_fno.py \
  --config configs/training/allen_cahn/reported/residual_fno.yaml
```

Short-rollout configs use the corresponding short-rollout training entry point
recorded in their study manifest. Each completed model directory contains
`training_config_resolved.json`, which records the effective parsed config.
The source YAML expresses intent; the resolved JSON is run provenance.

## Evaluation configs

Evaluation configs bind a dataset to a checkpoint and output directory. They
also define split selection, rollout length, diagnostics, and optional
evaluation-time corrections such as Cahn--Hilliard mass projection.

```bash
python scripts/evaluate_fno_rollout.py \
  --config configs/evaluation/allen_cahn/reported/residual_id.yaml
```

The standard evaluation set is ID plus low-parameter OOD, high-parameter OOD,
and initial-condition OOD. The support ladder instead evaluates all S0--S3
methods on the fixed A0--A4 shells.

## Seeds and output conventions

The Allen--Cahn confirmatory model seeds are `5101`, `5102`, and `5103`; the
Cahn--Hilliard seeds are `6102`, `6103`, and `6104`. The reported residual
models supply Allen--Cahn seed `5101` and Cahn--Hilliard seed `6102` wherever
those runs are reused. Training-support runs additionally use `5201`--`5203`
for same-support data and `5301`--`5303` for widened support.

Training outputs contain checkpoints, resolved config, history, and test
metrics. Use `best_model.pt` for report-facing and confirmatory evaluation;
`last_model.pt` records the final epoch and is not the default report
checkpoint. Rollout output directories contain `rollout_summary.json`,
per-trajectory metrics, and any generated diagnostic figures.

## Development and smoke configs

`development/` and directories named `smoke` provide small pipeline checks.
They are noncanonical unless a manifest explicitly says otherwise. They should
not be substituted into report comparisons.

## Study manifests

The [study manifests](studies/README.md) record questions, seeds, config sets,
runner metadata, datasets, methods, comparison references, analysis commands,
and canonical outputs. The read-only planner expands these relationships but
never launches an experiment:

```bash
python scripts/study.py list
python scripts/study.py plan allen_cahn_short_rollout
```

Historical shell wrappers have been removed. Their orchestration meaning and
replacement commands are preserved in the
[retirement record](../docs/script_retirement.md).

| Scientific area | Manifest |
|---|---|
| Reported Direct/Residual baselines | [reported_baselines.yaml](studies/reported_baselines.yaml) |
| Multi-seed robustness | [seed_sensitivity.yaml](studies/seed_sensitivity.yaml) |
| Allen--Cahn training support | [allen_cahn_training_support.yaml](studies/allen_cahn_training_support.yaml) |
| Allen--Cahn regularization | [allen_cahn_regularization.yaml](studies/allen_cahn_regularization.yaml) |
| Allen--Cahn short rollout | [allen_cahn_short_rollout.yaml](studies/allen_cahn_short_rollout.yaml) |
| Allen--Cahn combinations | [allen_cahn_combinations.yaml](studies/allen_cahn_combinations.yaml) |
| Cahn--Hilliard structure | [cahn_hilliard_structure.yaml](studies/cahn_hilliard_structure.yaml) |
| Support metric selection | [support_metric_selection.yaml](studies/support_metric_selection.yaml) |
| Formal support ladder | [support_ladder.yaml](studies/support_ladder.yaml) |

## Legacy path aliases

Current paths retain `training_data_audit`, `tier_a`, and `tier_b`. Their stable
human-facing names are `training_support`, `primary_combination_candidates`,
and `interaction_combination_candidates`, respectively. See
[the naming guide](../docs/naming.md); do not rewrite path values until the
atomic path migration.
