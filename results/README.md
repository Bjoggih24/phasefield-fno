# Results Layout

Generated artifacts are grouped by their role in the experiment.

```text
results/
  data/
    reported/              Main 512-trajectory training and ID datasets
    ood/                   Fixed OOD epsilon and initial-condition datasets
    development/           Small, debug, and medium datasets
    training_data_audit/   Allen-Cahn data-support follow-up datasets
  models/
    reported/              Direct and Residual FNO checkpoints used in the report
    seed_sensitivity/      Multi-seed residual FNO checkpoints
    training_data_audit/   Allen-Cahn data-support follow-up checkpoints
    development/           Smoke and legacy-small checkpoints
  evaluations/
    one_step/              Persistence, Direct FNO, and Residual FNO comparisons
    rollouts/              Autoregressive rollout metrics and figures
    comparisons/           Cross-method aggregate comparison tables
  analysis/
    failure_modes/         IC-family and spectral failure analysis
```

## Naming Guide

- `reported/` is the clean single-seed baseline used for the main report tables.
- `seed_sensitivity/` replaces the old `phase_a` name. It checks whether the
  residual FNO conclusions are robust across random model seeds.
- `training_data_audit/` replaces the old `phase_b` name. It checks whether the
  Allen-Cahn OOD-IC failure improves when the training data support changes.
- `ablations/` contains variants of the baseline method, such as Cahn-Hilliard
  mass projection.

## Main Reported Artifacts

### Data

```text
data/reported/allen_cahn/mixture_large.npz
data/reported/cahn_hilliard/mixture_large.npz
data/ood/<equation>/epsilon_low.npz
data/ood/<equation>/epsilon_high.npz
data/ood/<equation>/initial_conditions.npz
```

The reported training datasets are used for in-distribution training and test
rollouts. The OOD datasets are fixed stress tests reused across reported,
seed-sensitivity, and ablation evaluations.

### Models

```text
models/reported/<equation>/direct_fno/
models/reported/<equation>/residual_fno/
```

Use `best_model.pt` for reported performance. `last_model.pt` is retained to
show that later epochs can be worse than the validation-selected checkpoint.

### One-Step Evaluation

For each equation, `evaluations/one_step/reported/<equation>/` contains:

```text
persistence.{csv,json}
direct_fno_best.{csv,json}
direct_fno_last.{csv,json}
residual_fno_best.{csv,json}
residual_fno_last.{csv,json}
```

These files compare local one-step prediction against persistence.

### Reported Rollout Evaluation

Reported residual rollouts are under:

```text
evaluations/rollouts/reported/<equation>/
  id/
  ood_epsilon_low/
  ood_epsilon_high/
  ood_initial_conditions/
```

Each run contains:

- `rollout_summary.json`: aggregate metrics.
- `rollout_metrics.csv`: per-trajectory metrics.
- `figures/`: reference, prediction, error, and physical-diagnostic plots.

## Seed Sensitivity Results

`evaluations/rollouts/seed_sensitivity/` and
`models/seed_sensitivity/` contain the multi-seed residual FNO checks formerly
called Phase A.

Purpose:

- Allen-Cahn: verify that the OOD initial-condition failure is not just a bad
  random seed.
- Cahn-Hilliard: provide a multi-seed residual FNO baseline for later
  mass-projection comparisons.

Important files:

```text
evaluations/rollouts/seed_sensitivity/summary_by_seed.csv
evaluations/rollouts/seed_sensitivity/summary_mean_std.csv
```

The reported Cahn-Hilliard residual FNO is the same run as seed `6102` in this
seed-sensitivity layout.

## Allen-Cahn Training Data Audit Results

`data/training_data_audit/`, `models/training_data_audit/`, and
`evaluations/rollouts/training_data_audit/` contain the follow-up study formerly
called Phase B.

Purpose:

- `same_ic_1024_seed5201`: train on 1024 trajectories from the original IC
  distribution to test whether simply increasing same-distribution data fixes
  the Allen-Cahn OOD-IC failure.
- `wide_ic_512_seed5301` and `wide_ic_512_seed5302`: train on a widened
  512-trajectory IC distribution to test whether broader training support fixes
  the high-frequency OOD-IC failure.

Important files:

```text
evaluations/rollouts/training_data_audit/allen_cahn/summary.csv
evaluations/rollouts/training_data_audit/allen_cahn/wide_ic_seed_confirmation.csv
evaluations/rollouts/training_data_audit/allen_cahn/wide_ic_seed_confirmation_mean_std.csv
```

## Cahn-Hilliard Mass Projection Ablation

Mass projection is stored as a rollout ablation because it changes evaluation,
not training.

```text
evaluations/rollouts/ablations/mass_projection/cahn_hilliard/<seed>/<eval_set>/
```

The cross-seed comparison against the residual FNO baseline is:

```text
evaluations/comparisons/ablations/mass_projection/cahn_hilliard/
  comparison_by_seed.csv
  comparison_mean_std.csv
  comparison_delta_vs_baseline.csv
  comparison_report_table.md
```

Interpretation:

- The baseline method is the residual FNO without projection.
- The mass-projection method uses the same checkpoints, but projects each
  predicted Cahn-Hilliard state back to the initial mass.
- The comparison is averaged over the seed-sensitivity Cahn-Hilliard seeds.

## Development Artifacts

Older small Direct FNO rollouts are kept under:

```text
evaluations/rollouts/development/
models/development/
data/development/
```

These are useful for quick debugging and pipeline checks, but they are not the
source of the main report tables.
