# Script guide

YAML configs define individual generation, training, and evaluation runs.
Study manifests define relationships among runs: config sets, runners, methods,
comparisons, analysis order, resume policy, and canonical outputs.
`scripts/study.py` inspects those manifests and plans commands; it never
executes them. Historical shell wrappers have been removed, with provenance in
[`docs/script_retirement.md`](../docs/script_retirement.md).

Scripts are thin command-line interfaces. Reusable scientific and numerical
logic belongs under `src/phaseops/`. Commands below are minimal syntax examples,
not instructions to overwrite the completed tracked artifacts. Inspect the
declared output path before running any writing or expensive command.

## Data generation

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `generate_data.py` | Dispatch Allen--Cahn or Cahn--Hilliard generation from `--config`; equation validation remains in the typed loader. | Writes the config's `.npz`; expensive for full configs. | `python scripts/generate_data.py --config configs/data/allen_cahn/development/small.yaml` |

## Training

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `train_fno.py` | Train a supervised one-step FNO from `--config`. | Writes checkpoints and metrics; expensive. | `python scripts/train_fno.py --config configs/training/allen_cahn/reported/residual_fno.yaml` |
| `train_short_rollout_fno.py` | Train a multi-step autoregressive objective from `--config`. | Writes checkpoints and metrics; expensive. | `python scripts/train_short_rollout_fno.py --config configs/training/ablations/short_rollout/allen_cahn/smoke/seed5102_k3.yaml` |

## Evaluation

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `evaluate_fno_one_step.py` | Evaluate one checkpoint with `--dataset`, `--checkpoint`, optional split/output paths, and `--verbose`. | Writes only requested JSON/CSV; model inference can be costly. | `python scripts/evaluate_fno_one_step.py --dataset <data.npz> --checkpoint <best_model.pt>` |
| `evaluate_one_step_baselines.py` | Evaluate persistence and non-neural one-step baselines with `--dataset`; `--verbose` shows the full table. | Writes optional JSON/CSV; moderate. | `python scripts/evaluate_one_step_baselines.py --dataset <data.npz>` |
| `evaluate_fno_rollout.py` | Run autoregressive evaluation from `--config`; `--verbose` shows indices and the full terminal summary. | Writes rollout CSV/JSON and figures; potentially expensive. | `python scripts/evaluate_fno_rollout.py --config configs/evaluation/allen_cahn/reported/residual_id.yaml` |

## Comparison

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `compare_rollout_methods.py` | Compare repeated `--method name=root` inputs using `--equation`, `--reference-method`, and `--output-dir`. | Writes comparison CSV/Markdown; moderate. | `python scripts/study.py plan allen_cahn_short_rollout --section comparison` |
| `analyze_ac_data_support_ood_ic_diagnostics.py` | Compare Allen--Cahn OOD-IC subgroups from repeated `--method`, an `--output-dir`, and optional reference/evaluation names. | Writes diagnostic CSV/Markdown; moderate. | `python scripts/analyze_ac_data_support_ood_ic_diagnostics.py --help` |

## Dataset inspection

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `inspect_dataset.py` | Show compact dataset dimensions from `--dataset`; optional `--verbose`, `--figures-dir`, and `--n-examples` expose detail. | Read-only unless figures are requested; low to moderate. | `python scripts/inspect_dataset.py --dataset <data.npz>` |

## Artifact inventory

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `artifacts.py` | List manifest rows by optional `--type`, or verify existence, sizes, and optional `--hash` checksums without deserializing payloads. | Read-only; full hashing reads every artifact byte. | `python scripts/artifacts.py verify` |

## Study planning

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `study.py` | `list`, `show`, or `plan` a registered study; plan filters use `--section` and `--format json`. | Read-only and inexpensive; never loads arrays/checkpoints or runs jobs. | `python scripts/study.py plan support_ladder --section analysis` |

## Support-geometry analysis

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `analyze_ac_support_geometry.py` | Extract initial-condition features and fit empirical support geometry; optional output/calibration arguments. | Writes feature and summary artifacts; expensive. | `python scripts/analyze_ac_support_geometry.py --help` |
| `build_ac_support_metric_candidates.py` | Build fixed support-distance candidates from the geometry tables. | Writes candidate CSV/JSON; moderate. | `python scripts/build_ac_support_metric_candidates.py` |
| `analyze_ac_metric_candidates.py` | Compare candidate reliability metrics with cross-validation and bootstrap settings. | Writes metric tables/summary; expensive. | `python scripts/analyze_ac_metric_candidates.py` |
| `freeze_ac_support_metric.py` | Freeze the selected empirical metric from completed candidate evidence. | Writes the frozen metric specification; low. | `python scripts/freeze_ac_support_metric.py` |
| `analyze_ac_failure_boundary.py` | Fit and bootstrap boundary models using the frozen metric. | Writes failure-boundary evidence; expensive. | `python scripts/analyze_ac_failure_boundary.py` |
| `analyze_support_ladder.py` | Run one of `audit-supports`, `audit-shells`, `aggregate`, `reliability`, `breakpoints`, `adjusted-breakpoints`, `bootstrap`, or `synthesize`. | Writes the selected analysis stage; bootstrap is expensive and there is no `all` command. | `python scripts/analyze_support_ladder.py reliability` |

## Diagnostics

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `check_report_sensitivities.py` | Reproduce the report’s retrospective comparisons, paired counts and rank correlations from saved data. | Read-only, prints summaries. | `python scripts/check_report_sensitivities.py` |
| `analyze_rollout_failure_modes.py` | Join rollout errors to IC/spectral features for one run or `--analyze-all`; `--show-table` enables terminal tables. | Writes diagnostic CSV/JSON; full-tree mode can be expensive. | `python scripts/analyze_rollout_failure_modes.py --rollout-dir <rollout-dir> --dataset-path <data.npz>` |
| `probe_ac_pde_loss_scale.py` | Measure Allen--Cahn data/PDE loss scales for a trained checkpoint using bounded batches. | Writes one JSON; model inference can be costly. | `python scripts/probe_ac_pde_loss_scale.py --dataset <data.npz> --checkpoint <best_model.pt> --output-json <probe.json>` |

## Repository audit

| Script | Purpose and key arguments | Writes / cost | Minimal example |
|---|---|---|---|
| `audit_repository.py` | Frozen pre-cleanup inventory utility retained unchanged for provenance. | Can rewrite audit inventories; do not rerun during ordinary work. | `python scripts/audit_repository.py --help` |
