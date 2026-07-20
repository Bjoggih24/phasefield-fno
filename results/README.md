# Curated results

`results/` contains curated scientific evidence: compact comparisons,
cross-seed aggregates, diagnostics, reliability analyses, and synthesis tables.
It contains no trajectory datasets or neural-model checkpoints. Operational
datasets, checkpoints, and raw per-run rollout diagnostics live under
[`artifacts/`](../artifacts/README.md).

Study relationships and canonical outputs are declared in
[`configs/studies/`](../configs/studies/README.md). Inspect completion state
without loading a dataset or checkpoint:

```bash
python scripts/study.py plan <study-id>
```

## Study-oriented hierarchy

```text
results/
  baselines/          Reported one-step and rollout aggregates
  seed_sensitivity/   Cross-seed rollout summaries
  failure_analysis/   IC-family and spectral failure diagnostics
  ablations/          Allen--Cahn and Cahn--Hilliard method comparisons
  support_geometry/   Metric selection, failure boundary, and support ladder
  figures/            Reserved report-facing figure exports and manifest
```

`ablations/allen_cahn/` groups gradient-loss, PDE-residual, short-rollout,
training-support, and combined-method comparisons. The combined-method tree
separates primary candidates from interaction candidates.
`ablations/cahn_hilliard/structure_preservation/` groups hard mass projection,
soft mass penalties, and mean-free residual updates.

`support_geometry/allen_cahn/metric_selection/` contains the fixed feature
tables, candidate construction, comparison, rollout geometry, and frozen
metric. `failure_boundary/` contains the fitted boundary evidence. The
`support_ladder/` tree separates geometry, rollout aggregates, reliability,
pooled and shell-adjusted breakpoints, bootstrap uncertainty, and final
synthesis.

The raw numerical records in this tree are frozen evidence. Historical paths
embedded inside JSON, CSV, or Markdown payloads are intentionally preserved;
use the [migration ledger](../docs/path_migration.md) to resolve them. Active
code and documentation use the stable layout.

## Canonical summary index

| Evidence | Canonical summary |
|---|---|
| Reported one-step metrics | `baselines/one_step/<equation>/*_best.json` |
| Reported rollout aggregate | `baselines/rollouts/summary.csv` |
| Seed sensitivity | `seed_sensitivity/rollouts/summary_mean_std.csv` |
| Failure-mode analysis | `failure_analysis/combined/summary.json` |
| Allen--Cahn gradient loss | `ablations/allen_cahn/gradient_loss/gradient_sweep_0p1_1_10/comparison_report_table.md` |
| Allen--Cahn PDE residual | `ablations/allen_cahn/pde_residual/pde_weight_sweep_1e-8_1e-7_1e-6/comparison_report_table.md` |
| Allen--Cahn short rollout | `ablations/allen_cahn/short_rollout/short_rollout_k3_k5/comparison_report_table.md` |
| Allen--Cahn training support | `ablations/allen_cahn/training_support/support_sweep_original512_same1024_wide512/comparison_report_table.md` |
| Primary combinations | `ablations/allen_cahn/combined_methods/primary_combination_candidates/comparison_report_table.md` |
| Interaction combinations | `ablations/allen_cahn/combined_methods/interaction_combination_candidates/comparison_report_table.md` |
| Cahn--Hilliard projection | `ablations/cahn_hilliard/structure_preservation/mass_projection/comparison_report_table.md` |
| Frozen support metric | `support_geometry/allen_cahn/metric_selection/frozen_metric_spec.json` |
| Failure boundary | `support_geometry/allen_cahn/failure_boundary/failure_boundary_summary.json` |
| Support-ladder rollouts | `support_geometry/allen_cahn/support_ladder/rollouts/support_ladder_rollout_summary.json` |
| Support-ladder reliability | `support_geometry/allen_cahn/support_ladder/reliability/support_ladder_reliability_summary.json` |
| Breakpoint bootstrap | `support_geometry/allen_cahn/support_ladder/breakpoints/bootstrap/shell_adjusted_breakpoint_bootstrap_summary.json` |
| Final synthesis | `support_geometry/allen_cahn/support_ladder/synthesis/support_ladder_synthesis_summary.json` |

Directories named `development` or `smoke` remain noncanonical pipeline checks.
The future `figures/` area is currently only a placeholder; full report-figure
integration remains in progress.
