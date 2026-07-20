#!/usr/bin/env bash
set -euo pipefail

# Mass-penalty and gradient-loss sweeps.
#
# CH mass penalty:
#   mass_weight in {1, 10, 100}
#   seeds in {6102, 6103, 6104}
#
# AC gradient/H1 loss:
#   gradient_weight in {0.1, 1, 10}
#   seeds in {5101, 5102, 5103}
#
# This script assumes the supervised training bug has been fixed:
# A behavioral regression test now protects loss-weight propagation; this
# historical source check remains until the orchestration wrappers are retired.

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CH_MASS_WEIGHTS=("1" "10" "100")
CH_MASS_SLUGS=("lambda_1" "lambda_10" "lambda_100")
CH_SEEDS=("6102" "6103" "6104")

AC_GRADIENT_WEIGHTS=("0.1" "1" "10")
AC_GRADIENT_SLUGS=("gradient_0p1" "gradient_1" "gradient_10")
AC_SEEDS=("5101" "5102" "5103")

CH_DATASET_ID="results/data/reported/cahn_hilliard/mixture_large.npz"
CH_DATASET_OOD_HIGH="results/data/ood/cahn_hilliard/epsilon_high.npz"
CH_DATASET_OOD_LOW="results/data/ood/cahn_hilliard/epsilon_low.npz"
CH_DATASET_OOD_IC="results/data/ood/cahn_hilliard/initial_conditions.npz"

AC_DATASET_ID="results/data/reported/allen_cahn/mixture_large.npz"
AC_DATASET_OOD_HIGH="results/data/ood/allen_cahn/epsilon_high.npz"
AC_DATASET_OOD_LOW="results/data/ood/allen_cahn/epsilon_low.npz"
AC_DATASET_OOD_IC="results/data/ood/allen_cahn/initial_conditions.npz"

CH_BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/cahn_hilliard"
CH_MASS_PROJECTION_ROOT="results/evaluations/rollouts/ablations/mass_projection/cahn_hilliard"
AC_BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/allen_cahn"

SWEEP_LOG_ROOT="results/logs/ablations/fixed_loss_sweeps"
mkdir -p "$SWEEP_LOG_ROOT"

check_loss_training_is_fixed() {
  echo "Checking that train_supervised_fno passes loss_weights into train_one_epoch..."
  python - <<'PY'
from pathlib import Path

source = Path("src/phaseops/training/supervised.py").read_text(encoding="utf-8")

needle = """train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            prediction_mode=config.prediction_mode,
            loss_weights=loss_weights,
        )"""

if needle not in source:
    raise SystemExit(
        "Critical loss-weight bug still appears to be present: "
        "train_supervised_fno is not passing loss_weights to train_one_epoch."
    )

print("OK: loss_weights are passed into train_one_epoch.")
PY
}

write_ch_mass_training_config() {
  local mass_weight="$1"
  local mass_slug="$2"
  local seed="$3"

  local config_dir="configs/training/ablations/mass_penalty/cahn_hilliard/${mass_slug}"
  local output_dir="results/models/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}"
  local config_path="${config_dir}/seed${seed}.yaml"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${CH_DATASET_ID}
output_dir: ${output_dir}
seed: ${seed}
device: auto

training:
  batch_size: 32
  n_epochs: 200
  learning_rate: 0.0003
  weight_decay: 0.0001
  shuffle_train: true
  num_workers: 0
  prediction_mode: residual

loss:
  data_weight: 1.0
  mass_weight: ${mass_weight}.0
  gradient_weight: 0.0

one_step:
  include_x: true
  include_epsilon: true
  include_mobility: false

model:
  out_channels: 1
  modes: 24
  width: 64
  n_layers: 4
  projection_hidden_channels: 128
  activation: gelu
EOF

  echo "$config_path"
}

train_ch_mass_if_needed() {
  local mass_weight="$1"
  local mass_slug="$2"
  local seed="$3"

  local checkpoint="results/models/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}/best_model.pt"

  if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint exists, skipping CH training: $checkpoint"
    return
  fi

  local config_path
  config_path="$(write_ch_mass_training_config "$mass_weight" "$mass_slug" "$seed")"

  echo "============================================================"
  echo "Training CH mass penalty"
  echo "mass_weight=${mass_weight}, seed=${seed}"
  echo "config=${config_path}"
  echo "============================================================"

  mkdir -p "results/logs/ablations/mass_penalty/cahn_hilliard"
  python -u scripts/train_fno.py --config "$config_path" \
    |& tee "results/logs/ablations/mass_penalty/cahn_hilliard/train_${mass_slug}_seed${seed}.log"
}

write_ch_mass_eval_config() {
  local mass_slug="$1"
  local seed="$2"
  local eval_name="$3"
  local dataset_path="$4"
  local split="$5"

  local config_dir="configs/evaluation/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}"
  local config_path="${config_dir}/${eval_name}.yaml"
  local checkpoint="results/models/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}/best_model.pt"
  local output_dir="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}/${eval_name}"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${dataset_path}
checkpoint_path: ${checkpoint}
output_dir: ${output_dir}
device: auto
split: ${split}
n_examples: 100000
max_plots: 0
prediction_mode: auto
mass_projection: false

one_step:
  include_x: true
  include_epsilon: true
  include_mobility: false
EOF

  echo "$config_path"
}

evaluate_ch_mass() {
  local mass_slug="$1"
  local seed="$2"

  write_ch_mass_eval_config "$mass_slug" "$seed" "id" "$CH_DATASET_ID" "test" >/dev/null
  write_ch_mass_eval_config "$mass_slug" "$seed" "ood_epsilon_high" "$CH_DATASET_OOD_HIGH" "all" >/dev/null
  write_ch_mass_eval_config "$mass_slug" "$seed" "ood_epsilon_low" "$CH_DATASET_OOD_LOW" "all" >/dev/null
  write_ch_mass_eval_config "$mass_slug" "$seed" "ood_initial_conditions" "$CH_DATASET_OOD_IC" "all" >/dev/null

  mkdir -p "results/logs/ablations/mass_penalty/cahn_hilliard"

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="configs/evaluation/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}/${eval_name}.yaml"
    local summary_path="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard/${mass_slug}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "$summary_path" ]]; then
      echo "Rollout summary exists, skipping CH evaluation: $summary_path"
      continue
    fi

    echo "============================================================"
    echo "Evaluating CH mass penalty"
    echo "mass=${mass_slug}, seed=${seed}, eval=${eval_name}"
    echo "config=${config_path}"
    echo "============================================================"

    python -u scripts/evaluate_fno_rollout.py --config "$config_path" \
      |& tee "results/logs/ablations/mass_penalty/cahn_hilliard/eval_${mass_slug}_seed${seed}_${eval_name}.log"
  done
}

compare_ch_mass_sweep() {
  echo "============================================================"
  echo "Comparing fixed CH mass penalty sweep"
  echo "============================================================"

  mkdir -p "results/logs/ablations/mass_penalty/cahn_hilliard"

  python -u scripts/compare_rollout_methods.py \
    --method baseline="${CH_BASELINE_ROOT}" \
    --method mass_projection="${CH_MASS_PROJECTION_ROOT}" \
    --method mass_penalty_l1="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard/lambda_1" \
    --method mass_penalty_l10="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard/lambda_10" \
    --method mass_penalty_l100="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard/lambda_100" \
    --equation cahn_hilliard \
    --reference-method baseline \
    --output-dir "results/evaluations/comparisons/ablations/mass_penalty/cahn_hilliard/lambda_sweep_1_10_100" \
    |& tee "results/logs/ablations/mass_penalty/cahn_hilliard/compare_lambda_sweep_1_10_100.log"
}

write_ac_gradient_training_config() {
  local gradient_weight="$1"
  local gradient_slug="$2"
  local seed="$3"

  local config_dir="configs/training/ablations/gradient_loss/allen_cahn/${gradient_slug}"
  local output_dir="results/models/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}"
  local config_path="${config_dir}/seed${seed}.yaml"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${AC_DATASET_ID}
output_dir: ${output_dir}
seed: ${seed}
device: auto

training:
  batch_size: 32
  n_epochs: 200
  learning_rate: 0.0003
  weight_decay: 0.0001
  shuffle_train: true
  num_workers: 0
  prediction_mode: residual

loss:
  data_weight: 1.0
  mass_weight: 0.0
  gradient_weight: ${gradient_weight}

one_step:
  include_x: true
  include_epsilon: true
  include_mobility: false

model:
  out_channels: 1
  modes: 24
  width: 64
  n_layers: 4
  projection_hidden_channels: 128
  activation: gelu
EOF

  echo "$config_path"
}

train_ac_gradient_if_needed() {
  local gradient_weight="$1"
  local gradient_slug="$2"
  local seed="$3"

  local checkpoint="results/models/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}/best_model.pt"

  if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint exists, skipping AC training: $checkpoint"
    return
  fi

  local config_path
  config_path="$(write_ac_gradient_training_config "$gradient_weight" "$gradient_slug" "$seed")"

  echo "============================================================"
  echo "Training AC gradient loss"
  echo "gradient_weight=${gradient_weight}, seed=${seed}"
  echo "config=${config_path}"
  echo "============================================================"

  mkdir -p "results/logs/ablations/gradient_loss/allen_cahn"
  python -u scripts/train_fno.py --config "$config_path" \
    |& tee "results/logs/ablations/gradient_loss/allen_cahn/train_${gradient_slug}_seed${seed}.log"
}

write_ac_gradient_eval_config() {
  local gradient_slug="$1"
  local seed="$2"
  local eval_name="$3"
  local dataset_path="$4"
  local split="$5"

  local config_dir="configs/evaluation/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}"
  local config_path="${config_dir}/${eval_name}.yaml"
  local checkpoint="results/models/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}/best_model.pt"
  local output_dir="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}/${eval_name}"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${dataset_path}
checkpoint_path: ${checkpoint}
output_dir: ${output_dir}
device: auto
split: ${split}
n_examples: 100000
max_plots: 0
prediction_mode: auto
mass_projection: false

one_step:
  include_x: true
  include_epsilon: true
  include_mobility: false
EOF

  echo "$config_path"
}

evaluate_ac_gradient() {
  local gradient_slug="$1"
  local seed="$2"

  write_ac_gradient_eval_config "$gradient_slug" "$seed" "id" "$AC_DATASET_ID" "test" >/dev/null
  write_ac_gradient_eval_config "$gradient_slug" "$seed" "ood_epsilon_high" "$AC_DATASET_OOD_HIGH" "all" >/dev/null
  write_ac_gradient_eval_config "$gradient_slug" "$seed" "ood_epsilon_low" "$AC_DATASET_OOD_LOW" "all" >/dev/null
  write_ac_gradient_eval_config "$gradient_slug" "$seed" "ood_initial_conditions" "$AC_DATASET_OOD_IC" "all" >/dev/null

  mkdir -p "results/logs/ablations/gradient_loss/allen_cahn"

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="configs/evaluation/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}/${eval_name}.yaml"
    local summary_path="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/${gradient_slug}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "$summary_path" ]]; then
      echo "Rollout summary exists, skipping AC evaluation: $summary_path"
      continue
    fi

    echo "============================================================"
    echo "Evaluating AC gradient loss"
    echo "gradient=${gradient_slug}, seed=${seed}, eval=${eval_name}"
    echo "config=${config_path}"
    echo "============================================================"

    python -u scripts/evaluate_fno_rollout.py --config "$config_path" \
      |& tee "results/logs/ablations/gradient_loss/allen_cahn/eval_${gradient_slug}_seed${seed}_${eval_name}.log"
  done
}

compare_ac_gradient_sweep() {
  echo "============================================================"
  echo "Comparing fixed AC gradient loss sweep"
  echo "============================================================"

  mkdir -p "results/logs/ablations/gradient_loss/allen_cahn"

  python -u scripts/compare_rollout_methods.py \
    --method baseline="${AC_BASELINE_ROOT}" \
    --method gradient_0p1="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_0p1" \
    --method gradient_1="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_1" \
    --method gradient_10="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_10" \
    --equation allen_cahn \
    --reference-method baseline \
    --output-dir "results/evaluations/comparisons/ablations/gradient_loss/allen_cahn/gradient_sweep_0p1_1_10" \
    |& tee "results/logs/ablations/gradient_loss/allen_cahn/compare_gradient_sweep_0p1_1_10.log"
}

check_loss_training_is_fixed

echo "============================================================"
echo "Running fixed CH mass penalty sweep"
echo "============================================================"
for i in "${!CH_MASS_WEIGHTS[@]}"; do
  mass_weight="${CH_MASS_WEIGHTS[$i]}"
  mass_slug="${CH_MASS_SLUGS[$i]}"

  for seed in "${CH_SEEDS[@]}"; do
    train_ch_mass_if_needed "$mass_weight" "$mass_slug" "$seed"
    evaluate_ch_mass "$mass_slug" "$seed"
  done
done
compare_ch_mass_sweep

echo "============================================================"
echo "Running fixed AC gradient loss sweep"
echo "============================================================"
for i in "${!AC_GRADIENT_WEIGHTS[@]}"; do
  gradient_weight="${AC_GRADIENT_WEIGHTS[$i]}"
  gradient_slug="${AC_GRADIENT_SLUGS[$i]}"

  for seed in "${AC_SEEDS[@]}"; do
    train_ac_gradient_if_needed "$gradient_weight" "$gradient_slug" "$seed"
    evaluate_ac_gradient "$gradient_slug" "$seed"
  done
done
compare_ac_gradient_sweep

echo "============================================================"
echo "Fixed loss ablation sweeps complete."
echo
echo "CH mass penalty table:"
echo "results/evaluations/comparisons/ablations/mass_penalty/cahn_hilliard/lambda_sweep_1_10_100/comparison_report_table.md"
echo
echo "AC gradient loss table:"
echo "results/evaluations/comparisons/ablations/gradient_loss/allen_cahn/gradient_sweep_0p1_1_10/comparison_report_table.md"
echo "============================================================"
