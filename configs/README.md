# Configuration Layout

Configurations are grouped by the job they run, then by equation, then by
experiment status.

```text
configs/
  data/          Dataset generation configs
  training/      FNO training configs
  evaluation/    Rollout evaluation configs
```

## Status Labels

- `reported/`: canonical configs used for the main baseline results in
  `report/report.qmd`.
- `ood/`: dataset generation configs for fixed out-of-distribution evaluation
  sets.
- `development/`: smoke, debug, medium, or legacy-small configs.
- `seed_sensitivity/`: multi-seed robustness checks for the residual FNO
  baseline. This replaces the older `phase_a` name.
- `training_data_audit/`: Allen-Cahn OOD initial-condition follow-up study that
  tests whether the failure mode improves with different training data support.
  This replaces the older `phase_b` name.
- `ablations/`: structure-aware or physics-aware variants evaluated against the
  residual FNO baseline.

## Main Reported Pipeline

These are the baseline configs used for the central direct-vs-residual FNO
comparison.

### Generate Reported Training Data

```bash
python scripts/generate_allen_cahn_data.py \
  --config configs/data/allen_cahn/reported/mixture_large.yaml

python scripts/generate_cahn_hilliard_data.py \
  --config configs/data/cahn_hilliard/reported/mixture_large.yaml
```

### Generate OOD Evaluation Data

The OOD datasets are fixed benchmark datasets reused across reported rollouts,
seed-sensitivity checks, and ablations.

```text
configs/data/<equation>/ood/
  epsilon_low.yaml
  epsilon_high.yaml
  initial_conditions.yaml
```

### Train Reported FNO Baselines

```bash
python scripts/train_fno.py \
  --config configs/training/allen_cahn/reported/direct_fno.yaml

python scripts/train_fno.py \
  --config configs/training/allen_cahn/reported/residual_fno.yaml

python scripts/train_fno.py \
  --config configs/training/cahn_hilliard/reported/direct_fno.yaml

python scripts/train_fno.py \
  --config configs/training/cahn_hilliard/reported/residual_fno.yaml
```

### Evaluate Reported Residual FNO Rollouts

Each equation has four reported residual rollout configs:

```text
configs/evaluation/<equation>/reported/
  residual_id.yaml
  residual_ood_epsilon_low.yaml
  residual_ood_epsilon_high.yaml
  residual_ood_ic.yaml
```

Example:

```bash
python scripts/evaluate_fno_rollout.py \
  --config configs/evaluation/allen_cahn/reported/residual_ood_ic.yaml
```

## Seed Sensitivity

`seed_sensitivity/` contains the follow-up study formerly called Phase A.

Purpose:

- Check whether the Allen-Cahn OOD-IC failure is robust to model seed.
- Check multi-seed Cahn-Hilliard residual FNO behavior before mass-projection
  ablations.
- Include the reported seed as the first seed where relevant.

Key locations:

```text
configs/training/allen_cahn/seed_sensitivity/
configs/training/cahn_hilliard/seed_sensitivity/
configs/evaluation/seed_sensitivity/<equation>/<seed>/
```

Helper scripts:

```bash
./scripts/run_seed_sensitivity_training.sh
./scripts/run_seed_sensitivity_eval.sh
```

## Allen-Cahn Training Data Audit

`training_data_audit/` contains the follow-up study formerly called Phase B.

Purpose:

- Test whether the Allen-Cahn OOD initial-condition failure is solved by more
  data from the same IC distribution.
- Test whether it is solved by widening the IC training distribution toward
  higher Fourier modes, more interfaces, and sharper localized structures.

Key locations:

```text
configs/data/allen_cahn/training_data_audit/
configs/training/allen_cahn/training_data_audit/
configs/evaluation/training_data_audit/allen_cahn/
```

Helper scripts:

```bash
./scripts/run_ac_training_data_audit_data.sh
./scripts/run_ac_training_data_audit_training.sh
./scripts/run_ac_training_data_audit_eval.sh
./scripts/run_ac_training_data_audit_wide_ic_seed5302_eval.sh
```

## Cahn-Hilliard Mass Projection Ablation

The mass-projection ablation is a no-retraining rollout correction for
Cahn-Hilliard. It evaluates the same residual FNO checkpoints with
`mass_projection: true`.

```text
configs/evaluation/ablations/mass_projection/cahn_hilliard/<seed>/
```

Run:

```bash
./scripts/run_ch_mass_projection_eval.sh
```

Compare baseline and mass-projected rollouts:

```bash
python scripts/compare_rollout_methods.py \
  --method baseline=results/evaluations/rollouts/seed_sensitivity/cahn_hilliard \
  --method mass_projection=results/evaluations/rollouts/ablations/mass_projection/cahn_hilliard \
  --equation cahn_hilliard \
  --reference-method baseline \
  --output-dir results/evaluations/comparisons/ablations/mass_projection/cahn_hilliard
```

## Development Configs

The `development/` directories are useful for quick checks, but they are not the
source of the main report tables:

- `small.yaml`: original small dataset.
- `mixture_debug.yaml`: very small mixed-IC generation check.
- `mixture_medium.yaml`: intermediate dataset.
- `direct_fno_smoke.yaml` and `residual_fno_smoke.yaml`: short training checks.
- `direct_fno_small.yaml`: legacy small Direct FNO training/evaluation.
