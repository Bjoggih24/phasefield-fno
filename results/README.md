# Results guide

Canonical result relationships are declared in `configs/studies/`. Use
`python scripts/study.py plan <study-id>` to inspect expected outputs and their
current completion state without loading datasets or checkpoints.

## Purpose and current artifact policy

`results/` contains the tracked evidence for completed numerical experiments:
datasets, model checkpoints, resolved configs, evaluations, analyses, and
figures. Completed artifacts are currently tracked in ordinary Git. Git LFS is
not active, and no result paths are curated or migrated in this repository
state.

## Datasets

`data/reported/` contains the baseline 512-trajectory training/ID datasets;
`data/ood/` contains fixed parameter and initial-condition stress sets;
`data/formal_ladder/` contains S1--S3 training supports and A0--A4 shells;
`data/development/` contains small checks. The existing
`data/training_data_audit/` path stores same-support and widened-support
Allen--Cahn datasets.

Every dataset maps to a YAML file under `configs/data/`. Dataset binaries are
not loaded merely to navigate this tree.

## Models and resolved configs

`models/reported/` contains Direct and Residual FNO baselines. Additional model
trees preserve seed sensitivity, loss ablations, training-support changes,
short-rollout training, combined methods, mean-free Cahn--Hilliard updates, and
the formal support ladder. Each completed run contains `best_model.pt`,
`last_model.pt`, and `training_config_resolved.json`. Use the best validation
checkpoint for report-facing evaluation.

## Evaluations

`evaluations/one_step/reported/` compares persistence, Direct FNO, and Residual
FNO at one saved time step. `evaluations/rollouts/` stores autoregressive
results, normally with a compact `rollout_summary.json`, a per-trajectory CSV,
and figures. `evaluations/comparisons/` aggregates methods across seeds and
evaluation sets. `evaluations/diagnostics/` contains targeted IC-family and PDE
residual diagnostics rather than primary comparison tables.

## Scientific result groups

### Allen--Cahn ablations

The `gradient_loss`, `pde_residual`, and `short_rollout` trees separate spatial
regularization, equation-residual regularization, and multi-step training.
`data_support` compares original support, more data on that support, and widened
support. Cross-method tables live under matching paths in
`evaluations/comparisons/ablations/`.

### Cahn--Hilliard structure preservation

`mass_projection` is an evaluation-time correction using existing residual
checkpoints. `mass_penalty` and `mean_free_residual` contain retrained models.
The comparison tables record how directly each method controls mass alongside
rollout error.

### Combined methods

The combined Allen--Cahn results retain their legacy directory components.
They cover the primary combination candidates (`original_k3_gradient_10`,
`original_k3_pde_1e-6`, `wide_ic_k3`) and interaction combination candidates
(`wide_ic_k3_pde_1e-6`, `wide_ic_k3_gradient_10`, and
`original_k3_gradient_10_pde_1e-6`). Membership and references are declared in
the [combination manifest](../configs/studies/allen_cahn_combinations.yaml).

### Support metric and failure boundary

`analysis/support_geometry/allen_cahn/` contains extracted features, candidate
metrics, candidate comparisons, the frozen metric specification, rollout
scores, and the support-distance failure-boundary analysis. These outputs turn
an empirical feature space into one reproducible distance definition before it
is used by the formal ladder.

### Support ladder, reliability, and breakpoints

`analysis/support_geometry/allen_cahn/formal_ladder/` contains the S0--S3 and
A0--A4 audits. `rollout_analysis/` aggregates terminal, time-mean, maximum, and
energy errors. Its `inference/` directory contains reliability regressions,
paired support comparisons, pooled breakpoint fits, shell-adjusted fits, and
shell-stratified bootstrap uncertainty.

### Final support-geometry synthesis

`rollout_analysis/synthesis/` classifies the breakpoint evidence and joins it
to the fixed-budget support comparison. This is the canonical endpoint of the
support-geometry study, not a replacement for its underlying CSV evidence.

## Report-facing and development artifacts

Reported baselines, confirmatory comparisons, and the formal synthesis are
report-facing. Directories named `development` or `smoke` are pipeline checks.
Diagnostic tables support interpretation but are not automatically report
tables. Consult [the study guide](../docs/studies.md) for the role of each
artifact rather than assuming that every tracked figure belongs in the report.

## Canonical summary index

| Evidence | Canonical summary |
|---|---|
| Reported one-step metrics | `evaluations/one_step/reported/<equation>/*_best.json` |
| Reported rollouts | `evaluations/rollouts/reported/<equation>/<evaluation>/rollout_summary.json` |
| Seed sensitivity | `evaluations/rollouts/seed_sensitivity/summary_mean_std.csv` |
| Training support | `evaluations/comparisons/ablations/data_support/allen_cahn/support_sweep_original512_same1024_wide512/comparison_report_table.md` |
| Gradient loss | `evaluations/comparisons/ablations/gradient_loss/allen_cahn/gradient_sweep_0p1_1_10/comparison_report_table.md` |
| PDE residual | `evaluations/comparisons/ablations/pde_residual/allen_cahn/pde_weight_sweep_1e-8_1e-7_1e-6/comparison_report_table.md` |
| Short rollout | `evaluations/comparisons/ablations/short_rollout/allen_cahn/short_rollout_k3_k5/comparison_report_table.md` |
| Cahn--Hilliard mass penalty | `evaluations/comparisons/ablations/mass_penalty/cahn_hilliard/lambda_sweep_1_10_100/comparison_report_table.md` |
| Cahn--Hilliard structure | `evaluations/comparisons/ablations/mean_free_residual/cahn_hilliard/mean_free_vs_projection_and_penalty/comparison_report_table.md` |
| Primary combinations | `evaluations/comparisons/ablations/combined/allen_cahn/tier_a/tier_a_combinations/comparison_report_table.md` |
| Interaction combinations | `evaluations/comparisons/ablations/combined/allen_cahn/tier_b/tier_b_combinations/comparison_report_table.md` |
| Metric selection | `analysis/support_geometry/allen_cahn/metric_comparison/metric_comparison_summary.json` |
| Failure boundary | `analysis/support_geometry/allen_cahn/failure_cliff/failure_cliff_summary.json` |
| Support ladder | `analysis/support_geometry/allen_cahn/formal_ladder/rollout_analysis/formal_ladder_rollout_summary.json` |
| Reliability | `analysis/support_geometry/allen_cahn/formal_ladder/rollout_analysis/inference/formal_ladder_inference_summary.json` |
| Breakpoint bootstrap | `analysis/support_geometry/allen_cahn/formal_ladder/rollout_analysis/inference/breakpoints/shell_adjusted_breakpoint_bootstrap_summary.json` |
| Final synthesis | `analysis/support_geometry/allen_cahn/formal_ladder/rollout_analysis/synthesis/formal_ladder_support_geometry_summary.json` |

## Legacy path aliases and future separation

Path literals containing `training_data_audit`, `tier_a`, or `tier_b` are
retained provenance. Stable prose uses `training_support`,
`primary_combination_candidates`, and `interaction_combination_candidates`.
The later artifact-policy migration will separate a curated result set from
heavy reproducibility artifacts through explicit manifests; this pass does not
move or delete anything.
