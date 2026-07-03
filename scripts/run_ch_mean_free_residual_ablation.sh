#!/usr/bin/env bash
set -euo pipefail

# Ablation 5: Cahn--Hilliard mean-free residual FNO.
#
# Scientific question:
#   Does hard conservation built into the learned residual update match or
#   improve on post-step mass projection?
#
# Method:
#   The FNO predicts a raw residual delta_u.
#   We project the residual to zero spatial mean:
#
#     delta_u <- delta_u - mean_x(delta_u)
#
#   then predict:
#
#     u_{n+1} = u_n + delta_u.
#
# This guarantees one-step mean conservation and therefore rollout mass
# conservation up to floating-point precision.

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS=("6102" "6103" "6104")

TRAIN_CONFIG_ROOT="configs/training/ablations/mean_free_residual/cahn_hilliard"
EVAL_CONFIG_ROOT="configs/evaluation/ablations/mean_free_residual/cahn_hilliard"

MODEL_ROOT="results/models/ablations/mean_free_residual/cahn_hilliard"
ROLLOUT_ROOT="results/evaluations/rollouts/ablations/mean_free_residual/cahn_hilliard"
COMPARISON_ROOT="results/evaluations/comparisons/ablations/mean_free_residual/cahn_hilliard"
LOG_ROOT="results/logs/ablations/mean_free_residual/cahn_hilliard"

mkdir -p "$LOG_ROOT"

DATASET_ID="results/data/reported/cahn_hilliard/mixture_large.npz"
DATASET_OOD_HIGH="results/data/ood/cahn_hilliard/epsilon_high.npz"
DATASET_OOD_LOW="results/data/ood/cahn_hilliard/epsilon_low.npz"
DATASET_OOD_IC="results/data/ood/cahn_hilliard/initial_conditions.npz"

BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/cahn_hilliard"
MASS_PROJECTION_ROOT="results/evaluations/rollouts/ablations/mass_projection/cahn_hilliard"
MASS_PENALTY_L1_ROOT="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard/lambda_1"

check_prediction_mode_available() {
  echo "Checking mean_free_residual implementation..."
  python - <<'PY'
from pathlib import Path

supervised = Path("src/phaseops/training/supervised.py").read_text(encoding="utf-8")
rollout = Path("src/phaseops/training/rollout.py").read_text(encoding="utf-8")

if "mean_free_residual" not in supervised:
    raise SystemExit("mean_free_residual not found in supervised.py")
if "mean_free_residual" not in rollout:
    raise SystemExit("mean_free_residual not found in rollout.py")

print("OK: mean_free_residual appears in supervised and rollout code.")
PY
}

write_training_config() {
  local seed="$1"

  local config_dir="${TRAIN_CONFIG_ROOT}"
  local output_dir="${MODEL_ROOT}/seed${seed}"
  local config_path="${config_dir}/seed${seed}.yaml"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${DATASET_ID}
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
  prediction_mode: mean_free_residual

loss:
  data_weight: 1.0
  mass_weight: 0.0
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

train_model_if_needed() {
  local seed="$1"
  local checkpoint="${MODEL_ROOT}/seed${seed}/best_model.pt"

  if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint exists, skipping training: $checkpoint"
    return
  fi

  local config_path
  config_path="$(write_training_config "$seed")"

  echo "============================================================"
  echo "Training CH mean-free residual model"
  echo "seed=${seed}"
  echo "config=${config_path}"
  echo "============================================================"

  python -u scripts/train_fno.py --config "$config_path" \
    |& tee "${LOG_ROOT}/train_seed${seed}.log"
}

write_eval_config() {
  local seed="$1"
  local eval_name="$2"
  local dataset_path="$3"
  local split="$4"

  local config_dir="${EVAL_CONFIG_ROOT}/seed${seed}"
  local config_path="${config_dir}/${eval_name}.yaml"
  local checkpoint="${MODEL_ROOT}/seed${seed}/best_model.pt"
  local output_dir="${ROLLOUT_ROOT}/seed${seed}/${eval_name}"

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

evaluate_model() {
  local seed="$1"

  write_eval_config "$seed" "id" "$DATASET_ID" "test" >/dev/null
  write_eval_config "$seed" "ood_epsilon_high" "$DATASET_OOD_HIGH" "all" >/dev/null
  write_eval_config "$seed" "ood_epsilon_low" "$DATASET_OOD_LOW" "all" >/dev/null
  write_eval_config "$seed" "ood_initial_conditions" "$DATASET_OOD_IC" "all" >/dev/null

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="${EVAL_CONFIG_ROOT}/seed${seed}/${eval_name}.yaml"
    local summary_path="${ROLLOUT_ROOT}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "$summary_path" ]]; then
      echo "Rollout summary exists, skipping evaluation: $summary_path"
      continue
    fi

    echo "============================================================"
    echo "Evaluating CH mean-free residual model"
    echo "seed=${seed}, eval=${eval_name}"
    echo "config=${config_path}"
    echo "============================================================"

    python -u scripts/evaluate_fno_rollout.py --config "$config_path" \
      |& tee "${LOG_ROOT}/eval_seed${seed}_${eval_name}.log"
  done
}

compare_methods() {
  echo "============================================================"
  echo "Comparing CH mean-free residual ablation"
  echo "============================================================"

  python -u scripts/compare_rollout_methods.py \
    --method baseline="${BASELINE_ROOT}" \
    --method mass_projection="${MASS_PROJECTION_ROOT}" \
    --method mass_penalty_l1="${MASS_PENALTY_L1_ROOT}" \
    --method mean_free_residual="${ROLLOUT_ROOT}" \
    --equation cahn_hilliard \
    --reference-method baseline \
    --output-dir "${COMPARISON_ROOT}/mean_free_vs_projection_and_penalty" \
    |& tee "${LOG_ROOT}/compare_mean_free_vs_projection_and_penalty.log"
}

check_prediction_mode_available

for seed in "${SEEDS[@]}"; do
  train_model_if_needed "$seed"
  evaluate_model "$seed"
done

compare_methods

echo "============================================================"
echo "CH mean-free residual ablation complete."
echo
echo "Main table:"
echo "${COMPARISON_ROOT}/mean_free_vs_projection_and_penalty/comparison_report_table.md"
echo
echo "Delta table:"
echo "${COMPARISON_ROOT}/mean_free_vs_projection_and_penalty/comparison_delta_vs_baseline.csv"
echo "============================================================"