# Results Layout

Generated artifacts are grouped by their role in the experiment.

```text
results/
  data/
    reported/       Main 512-trajectory training and ID datasets
    ood/            Separate epsilon and initial-condition stress tests
    development/    Small, debug, and medium datasets
  models/
    reported/       Direct and Residual FNO checkpoints used in the report
    development/    Smoke and legacy-small checkpoints
  evaluations/
    one_step/       Persistence, Direct FNO, and Residual FNO comparisons
    rollouts/       Autoregressive evaluation metrics and figures
  analysis/
    failure_modes/  IC-family and spectral failure analysis
```

## Main Reported Artifacts

### Data

- `data/reported/allen_cahn/mixture_large.npz`
- `data/reported/cahn_hilliard/mixture_large.npz`
- `data/ood/<equation>/epsilon_low.npz`
- `data/ood/<equation>/epsilon_high.npz`
- `data/ood/<equation>/initial_conditions.npz`

### Models

- `models/reported/<equation>/direct_fno/`
- `models/reported/<equation>/residual_fno/`

Use `best_model.pt` for reported performance. `last_model.pt` is retained to
show that later epochs can be worse than the validation-selected checkpoint.

### One-Step Evaluation

For each equation, `evaluations/one_step/reported/<equation>/` contains:

- `persistence.{csv,json}`
- `direct_fno_best.{csv,json}`
- `direct_fno_last.{csv,json}`
- `residual_fno_best.{csv,json}`
- `residual_fno_last.{csv,json}`

### Rollout Evaluation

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

The cross-run table is `evaluations/rollouts/reported/summary.csv`.

Older small Direct FNO rollouts are kept under
`evaluations/rollouts/development/`.
