# Rollout Failure Analysis

This directory contains the output of:

```bash
python scripts/analyze_rollout_failure_modes.py --analyze-all
```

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
  table across all rollout suites.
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

In particular, `worst_trajectories.csv` and `numeric_correlations.csv` show that
the Allen-Cahn failure is concentrated in high-frequency random Fourier initial
conditions.
