# Rollout Failure Analysis

This directory contains enriched rollout-analysis outputs from:

```bash
python scripts/analyze_rollout_failure_modes.py --analyze-all
```

The analysis uses the reported rollout suites, not the later seed-sensitivity or
training-data-audit rollouts.

## Layout

```text
failure_modes/
  combined/   Tables joining all reported rollout suites
  runs/       One analysis directory per equation and evaluation set
```

## Combined Files

- `combined/by_ic_kind.csv`: error and physical metrics grouped by IC family.
- `combined/numeric_correlations.csv`: correlations between rollout error and
  scalar trajectory/spectral features.
- `combined/trajectory_failure_features.csv`: full enriched per-trajectory
  table across all reported rollout suites.
- `combined/summary.json`: analysis settings and source paths.

## Per-Run Files

Each directory under `runs/<equation>/<evaluation>/` contains:

- `by_ic_kind.csv`: grouped IC-family statistics.
- `numeric_correlations.csv`: ranked correlations for that run.
- `trajectory_failure_features.csv`: rollout metrics joined with metadata and
  spectral features.
- `worst_trajectories.csv`: highest-error trajectories.
- `failure_analysis_summary.json`: run-level provenance and output paths.

The main report failure case is:

```text
runs/allen_cahn/ood_initial_conditions/
```

In particular:

- `worst_trajectories.csv` shows that the largest Allen-Cahn OOD-IC errors are
  concentrated in random-Fourier initial conditions.
- `numeric_correlations.csv` shows that the final rollout error is strongly
  correlated with high-frequency spectral power and weakly correlated with
  epsilon.

## Relation To Later Studies

This folder explains the original reported failure mode. The follow-up studies
live elsewhere:

- Multi-seed robustness check: `results/evaluations/rollouts/seed_sensitivity/`
- Allen-Cahn training-data support audit:
  `results/evaluations/rollouts/training_data_audit/`
- Cahn-Hilliard mass projection ablation:
  `results/evaluations/rollouts/ablations/mass_projection/`

So the story is:

1. `failure_modes/` identifies the Allen-Cahn OOD-IC high-frequency failure.
2. `seed_sensitivity/` checks that the failure is robust across model seeds.
3. `training_data_audit/` checks whether changing training data support fixes
   the failure.
4. `ablations/mass_projection/` is separate and targets Cahn-Hilliard mass
   conservation, not the Allen-Cahn high-frequency failure.
