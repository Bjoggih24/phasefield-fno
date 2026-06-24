# Configuration Layout

Configurations are grouped first by what they do, then by equation and status.

```text
configs/
  data/          Dataset generation
  training/      Model training
  evaluation/    Autoregressive rollout evaluation
```

Within each equation:

- `reported/` contains configurations used for the main results in
  `report/report.qmd`.
- `ood/` contains out-of-distribution dataset generation configurations.
- `development/` contains debug, smoke, medium, or legacy-small runs.

## Reported Pipeline

### Generate data

```bash
python scripts/generate_allen_cahn_data.py \
  --config configs/data/allen_cahn/reported/mixture_large.yaml

python scripts/generate_cahn_hilliard_data.py \
  --config configs/data/cahn_hilliard/reported/mixture_large.yaml
```

### Train Direct FNO baselines

```bash
python scripts/train_fno.py \
  --config configs/training/allen_cahn/reported/direct_fno.yaml

python scripts/train_fno.py \
  --config configs/training/cahn_hilliard/reported/direct_fno.yaml
```

### Train Residual FNO baselines

```bash
python scripts/train_fno.py \
  --config configs/training/allen_cahn/reported/residual_fno.yaml

python scripts/train_fno.py \
  --config configs/training/cahn_hilliard/reported/residual_fno.yaml
```

### Evaluate reported Residual FNO rollouts

Each equation has four reported evaluation configs:

- `residual_id.yaml`
- `residual_ood_epsilon_low.yaml`
- `residual_ood_epsilon_high.yaml`
- `residual_ood_ic.yaml`

Example:

```bash
python scripts/evaluate_fno_rollout.py \
  --config configs/evaluation/allen_cahn/reported/residual_ood_ic.yaml
```

## Development Configs

The `development/` directories are useful for pipeline checks, but they are not
the source of the main report tables:

- `small.yaml`: original small dataset.
- `mixture_debug.yaml`: very small mixed-IC generation check.
- `mixture_medium.yaml`: intermediate dataset.
- `direct_fno_smoke.yaml` and `residual_fno_smoke.yaml`: short training checks.
- `direct_fno_small.yaml`: legacy small Direct FNO training/evaluation.
