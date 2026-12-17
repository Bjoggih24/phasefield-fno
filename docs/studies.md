# Scientific study overview

This page maps scientific questions to current configs and tracked evidence.
Run composition is specified more mechanically in the
[study manifests](../configs/studies/README.md).

Inspect any study without running it with `python scripts/study.py show
<study-id>` or print its deterministic command plan with `python
scripts/study.py plan <study-id>`. Individual support-ladder stages use the
named subcommands documented in [the script guide](../scripts/README.md).

## 1. Reported baselines

- **Scientific question:** Do Direct and Residual FNO time steppers improve on
  persistence locally, and does the residual formulation remain accurate under
  autoregressive use?
- **Equation:** Allen--Cahn and Cahn--Hilliard.
- **Training data:** The two reported 512-trajectory mixture datasets.
- **Methods:** Persistence, Direct FNO, and Residual FNO for one-step tests;
  Residual FNO for the canonical long rollouts.
- Direct models use seeds 5001 (Allen-Cahn) and 6002 (Cahn-Hilliard).
  Residual models use 5101 and 6102, respectively.
- **Evaluation sets:** ID, low and high parameter OOD, and initial-condition OOD.
- **Primary metrics:** Relative L2 error, terminal and maximum rollout error,
  energy monotonicity, and Cahn--Hilliard mass drift.
- **Canonical summary files:** [one-step results](../results/baselines/one_step/)
  and [reported rollouts](../artifacts/rollouts/reported/).
- **Main conclusion:** Residual prediction is the strong ID baseline used by
  the subsequent reliability and intervention studies.
- **Report role:** Establishes the main learned-operator baseline and local
  versus rollout distinction. Full canonical Direct-FNO long rollouts were not
  produced.

## 2. Seed sensitivity

- **Scientific question:** Are the central Residual-FNO rollout conclusions
  robust to model initialization?
- **Equation:** Allen--Cahn and Cahn--Hilliard.
- **Training data:** The reported dataset for each equation.
- **Methods:** Residual FNO with matched hyperparameters.
- **Seeds:** 5101, 5102, 5103 and 6102, 6103, 6104. The first seed for each
  equation reuses the reported model.
- **Evaluation sets:** The standard ID and three OOD sets.
- **Primary metrics:** Cross-seed means and standard deviations of rollout
  relative error, energy diagnostics, and mass drift.
- **Canonical summary files:** [by-seed table](../results/seed_sensitivity/rollouts/summary_by_seed.csv)
  and [mean/std table](../results/seed_sensitivity/rollouts/summary_mean_std.csv).
- **Main conclusion:** The main failure and conservation patterns are not
  artifacts of one random model seed.
- **Report role:** Supplies uncertainty across trained models and the reference
  roots for most ablations.

## 3. Allen--Cahn failure-mode analysis

- **Scientific question:** Which initial-condition and spectral features
  distinguish accurate from failed rollouts, and can failure remain physically
  plausible?
- **Equation:** Allen--Cahn, with parallel baseline diagnostics retained for
  Cahn--Hilliard.
- **Training data:** Reported mixture data.
- **Methods:** Reported Residual FNO, IC-family stratification, spectral feature
  extraction, and trajectory-level correlation analysis.
- **Seeds:** Reported seeds 5101 and 6102.
- **Evaluation sets:** All reported ID and OOD sets.
- **Primary metrics:** Terminal/maximum relative L2 error, high-frequency
  spectral content, energy increase, and mass drift.
- **Canonical summary files:** [combined analysis](../results/failure_analysis/combined/summary.json)
  and [Allen--Cahn OOD-IC features](../results/failure_analysis/runs/allen_cahn/ood_initial_conditions/trajectory_failure_features.csv).
- **Main conclusion:** High-frequency initial-condition OOD is the dominant
  Allen--Cahn failure; badly inaccurate rollouts can still dissipate energy.
- **Report role:** Motivates support-aware evaluation rather than treating
  physical stability as sufficient accuracy evidence.

## 4. Cahn--Hilliard structure preservation

- **Scientific question:** Should mass conservation be imposed after each
  rollout step, encouraged by a soft penalty, or built into the predicted
  update?
- **Equation:** Cahn--Hilliard.
- **Training data:** Reported Cahn--Hilliard mixture data.
- **Methods:** Residual baseline, evaluation-time hard mass projection, mass
  penalties with weights 1, 10, and 100, and mean-free residual prediction.
- **Seeds:** 6102, 6103, and 6104.
- **Evaluation sets:** Standard ID and OOD sets.
- **Primary metrics:** State error, maximum absolute mass drift, energy
  diagnostics, and cross-seed variability.
- **Canonical summary files:** [projection comparison](../results/ablations/cahn_hilliard/structure_preservation/mass_projection/comparison_report_table.md),
  [penalty sweep](../results/ablations/cahn_hilliard/structure_preservation/mass_penalty/lambda_sweep_1_10_100/comparison_report_table.md),
  and [joint structure comparison](../results/ablations/cahn_hilliard/structure_preservation/mean_free_residual/mean_free_vs_projection_and_penalty/comparison_report_table.md).
- **Main conclusion:** Projection and mean-free updates enforce mass directly;
  a soft penalty provides a weaker tradeoff and requires retraining.
- **Report role:** Separates invariant enforcement from predictive accuracy.

## 5. Allen--Cahn gradient loss

- **Scientific question:** Does penalizing spatial-gradient error improve
  high-frequency rollout reliability?
- **Equation:** Allen--Cahn.
- **Training data:** Reported mixture data.
- **Methods:** Residual baseline and gradient weights 0.1, 1, and 10.
- **Seeds:** 5101, 5102, and 5103.
- **Evaluation sets:** Standard ID and OOD sets.
- **Primary metrics:** Rollout relative error, spatial fidelity, and energy
  diagnostics.
- **Canonical summary files:** [gradient comparison](../results/ablations/allen_cahn/gradient_loss/gradient_sweep_0p1_1_10/comparison_report_table.md).
- **Main conclusion:** Gradient regularization targets local spatial structure
  but does not substitute for broad initial-condition support.
- **Report role:** Provides the H1-style regularization arm of the intervention
  comparison.

## 6. Allen--Cahn PDE residual

- **Scientific question:** Does an Allen--Cahn residual penalty improve
  autoregressive accuracy or physical consistency?
- **Equation:** Allen--Cahn.
- **Training data:** Reported mixture data.
- **Methods:** Residual baseline and PDE weights `1e-8`, `1e-7`, and `1e-6`;
  the smoke run is noncanonical.
- **Seeds:** 5101, 5102, and 5103.
- **Evaluation sets:** Standard ID and OOD sets.
- **Primary metrics:** Rollout relative error, equation residual, and energy
  diagnostics.
- **Canonical summary files:** [PDE-weight comparison](../results/ablations/allen_cahn/pde_residual/pde_weight_sweep_1e-8_1e-7_1e-6/comparison_report_table.md).
- **Main conclusion:** Equation regularization addresses a different mechanism
  from support expansion and multi-step training.
- **Report role:** Supplies the equation-aware regularization arm.

## 7. Allen--Cahn short-rollout training

- **Scientific question:** Does optimizing over several autoregressive steps
  reduce error accumulation relative to one-step training?
- **Equation:** Allen--Cahn.
- **Training data:** Reported mixture data.
- **Methods:** One-step baseline, K3, and K5 objectives; a K3 smoke config is
  retained only for pipeline validation.
- **Seeds:** 5101, 5102, and 5103.
- **Evaluation sets:** Standard ID and OOD sets.
- **Primary metrics:** Terminal, maximum, and time-mean rollout error plus
  energy diagnostics.
- **Canonical summary files:** [K3/K5 comparison](../results/ablations/allen_cahn/short_rollout/short_rollout_k3_k5/comparison_report_table.md).
- **Main conclusion:** Multi-step optimization targets autoregressive error
  accumulation but cannot by itself create missing input support.
- **Report role:** Tests objective-horizon mismatch.

## 8. Same-support versus widened-support training

- **Scientific question:** Is OOD-IC failure caused by too few samples or by a
  support mismatch?
- **Equation:** Allen--Cahn.
- **Training data:** Original-support 512, same-support 1024, and widened-support
  512 trajectory datasets.
- **Methods:** Matched residual models; the canonical comparison also includes
  the gradient-weight-10 reference.
- **Seeds:** Baseline 5101--5103, same-support 5201--5203, and widened-support
  5301--5303.
- **Evaluation sets:** Standard ID and OOD sets, with own-ID checks in the
  legacy result layout.
- **Primary metrics:** Cross-seed rollout errors by set and IC family.
- **Canonical summary files:** [support comparison](../results/ablations/allen_cahn/training_support/support_sweep_original512_same1024_wide512/comparison_report_table.md)
  and [IC-kind diagnostic](../results/ablations/allen_cahn/training_support/diagnostics/ood_initial_conditions_by_ic_kind/).
- The mean OOD-IC error fell by 4.40% with more trajectories and by
  97.84% with wider coverage. Multiple generator settings changed.

## 9. Combined methods

- **Scientific question:** Do support expansion, short-rollout training, and
  physical regularizers provide complementary gains when combined?
- **Equation:** Allen--Cahn.
- **Training data:** Reported and widened-support datasets.
- **Methods:** K3 plus gradient 10, K3 plus PDE `1e-6`, widened support plus K3,
  and three pairwise/three-objective interaction candidates. Single-method
  references remain in both comparisons.
- **Seeds:** 5101, 5102, and 5103.
- **Evaluation sets:** Standard ID and OOD sets.
- **Primary metrics:** Cross-seed rollout error and energy diagnostics relative
  to the original-support baseline.
- **Canonical summary files:** [primary candidates](../results/ablations/allen_cahn/combined_methods/primary_combination_candidates/comparison_report_table.md)
  and [interaction candidates](../results/ablations/allen_cahn/combined_methods/interaction_combination_candidates/comparison_report_table.md).
- **Main conclusion:** The interventions are mechanistically distinct, so
  combination performance must be read against each component reference.
- **Report role:** Synthesizes intervention tradeoffs before the controlled support
  study.

## 10. Support-metric selection

- **Scientific question:** Which reproducible distance from the empirical
  training cloud best predicts Allen--Cahn rollout failure without using error
  to fit each query point?
- **Equation:** Allen--Cahn.
- **Training data:** Original and widened training-support feature tables.
- **Methods:** Feature extraction, global and family-conditioned standardized
  geometry, nearest-neighbor and neighbor-mean distances, direct feature
  candidates, cross-validation, bootstrap ranking, and metric freezing.
- **Seeds:** Trained-model seeds 5101--5103 and 5301--5303; analysis randomness
  is recorded in the summary JSON.
- **Evaluation sets:** ID and standard OOD sets, with OOD-IC as the primary
  reliability stress test.
- **Primary metrics:** Spearman correlation, predictive cross-validated R2,
  log-error improvement, and seed stability.
- **Canonical summary files:** [candidate comparison](../results/support_geometry/allen_cahn/metric_selection/comparison/metric_comparison_summary.json)
  and [frozen metric](../results/support_geometry/allen_cahn/metric_selection/frozen_metric_spec.json).
- The five methods share the same 64 OOD-IC trajectories. The selected
  diagnostic ranked first among distances on their terminal errors. The
  direct 95%-power mode scored slightly higher overall. Only the distance
  changes with the reference training examples at fixed input.
- **Report role:** Defines the ruler used by every later support-distance claim.

## 11. Support ladder

- **Scientific question:** Under a fixed training budget, how does increasing
  support breadth change accuracy across a matched sequence of evaluation
  shells?
- **Equation:** Allen--Cahn.
- **Training data:** S0 original support; S1, S2, and S3 progressively broader
  matched-budget supports.
- **Methods:** K3 models on each support. S0 reuses original-support K3
  checkpoints.
- **Seeds:** 5101, 5102, and 5103.
- **Evaluation sets:** A0, A1, A2, A3, and A4.
- **Primary metrics:** Terminal, time-mean, maximum, and energy error matrices.
- **Canonical summary files:** [support audit](../results/support_geometry/allen_cahn/support_ladder/geometry/support_level_audit.json),
  [shell audit](../results/support_geometry/allen_cahn/support_ladder/geometry/shell_audit.json),
  and [rollout summary](../results/support_geometry/allen_cahn/support_ladder/rollouts/support_ladder_rollout_summary.json).
- S2 had the lowest mean terminal error on A2 through A4 among the four
  conditions. S1 had the lowest mean on the two inner shells.
- **Report role:** Provides the controlled support-breadth experiment.

## 12. Reliability analysis

- **Scientific question:** Does frozen support distance explain error after
  controlling for shell, and do adjacent support expansions improve paired
  trajectories?
- **Equation:** Allen--Cahn.
- **Training data:** S0--S3.
- **Methods:** Distance/error correlations, shell-controlled regression,
  reliability model comparison, and paired bootstrap comparisons.
- **Seeds:** Three model seeds, averaged before trajectory-level inference;
  resampling seeds are stored in analysis outputs.
- **Evaluation sets:** A0--A4.
- **Primary metrics:** Spearman correlation, regression coefficients,
  cross-validated fit, and paired error differences.
- **Canonical summary files:** [inference summary](../results/support_geometry/allen_cahn/support_ladder/reliability/support_ladder_reliability_summary.json)
  and [model comparison](../results/support_geometry/allen_cahn/support_ladder/reliability/reliability_model_comparison.csv).
- **Main conclusion:** Distance remains informative, but its terminal-error
  association weakens as support broadens.
- **Report role:** Turns the ladder into a reliability analysis rather than a
  table of average errors alone.

## 13. Breakpoint analysis and bootstrap

- **Scientific question:** Is there evidence for a reliability knee, and does
  it survive control for shell identity and shell-stratified resampling?
- **Equation:** Allen--Cahn.
- **Training data:** S0--S3.
- **Methods:** Linear, discontinuous, and continuous segmented fits; pooled and
  shell-adjusted comparisons; shell-stratified bootstrap.
- **Seeds:** Three trained-model seeds are averaged; analysis and bootstrap
  seeds are recorded in the summaries.
- **Evaluation sets:** A0--A4.
- **Primary metrics:** Cross-validation, BIC, breakpoint position, slope change,
  and bootstrap support fractions.
- **Canonical summary files:** [pooled comparison](../results/support_geometry/allen_cahn/support_ladder/breakpoints/pooled/breakpoint_model_summary.json),
  [shell-adjusted comparison](../results/support_geometry/allen_cahn/support_ladder/breakpoints/shell_adjusted/shell_adjusted_breakpoint_model_summary.json),
  and [bootstrap summary](../results/support_geometry/allen_cahn/support_ladder/breakpoints/bootstrap/shell_adjusted_breakpoint_bootstrap_summary.json).
- For terminal error, the shell-adjusted evidence for flattening was strong
  at S0 and qualified at S1. S2 failed the shape checks and the selection
  rule favored a linear fit at S3. Other error summaries differ.
- **Report role:** Qualifies which apparent failure boundaries are reportable.

## 14. Final support-geometry synthesis

- **Scientific question:** What combined claim is justified by support breadth,
  distance/error association, model selection, and bootstrap stability?
- **Equation:** Allen--Cahn.
- **Training data:** S0--S3 with the fixed A0--A4 benchmark.
- **Methods:** Deterministic join and evidence classification of the ladder,
  reliability, breakpoint, and bootstrap outputs.
- **Seeds:** The same three-seed ensemble; no additional model fitting.
- **Evaluation sets:** A0--A4.
- **Primary metrics:** Best support by shell, support-wise distance/error
  correlations, and classified breakpoint evidence.
- **Canonical summary files:** [synthesis JSON](../results/support_geometry/allen_cahn/support_ladder/synthesis/support_ladder_synthesis_summary.json)
  and [evidence table](../results/support_geometry/allen_cahn/support_ladder/synthesis/breakpoint_evidence_synthesis.csv).
- S2 had the lowest mean terminal error on the outer shells. S3 had the
  lowest time-mean and maximum errors on A4. The terminal fits do not
  establish a universal reliability boundary.
- **Report role:** Final evidence statement for the support-generalization
  narrative.
