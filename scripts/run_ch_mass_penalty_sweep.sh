#!/usr/bin/env bash
set -euo pipefail

# Cahn--Hilliard mass-penalty ablation sweep.
#
# This script trains/evaluates:
#   lambda_mass in {1, 10, 100}
#   seeds in {6102, 6103, 6104}
#
# The existing lambda_10_seed6102 smoke run is reused if present.

LAMBDA_VALUES=("1" "10" "100")
SEEDS=("6102" "6103" "6104")

TRAIN_CONFIG_ROOT="configs/training/ablations/mass_penalty/cahn_hilliard"
EVAL_CONFIG_ROOT="configs/evaluation/ablations/mass_penalty/cahn_hilliard"

MODEL_ROOT="results/models/ablations/mass_penalty/cahn_hilliard"
ROLLOUT_ROOT="results/evaluations/rollouts/ablations/mass_penalty/cahn_hilliard"
COMPARISON_ROOT="results/evaluations/comparisons/ablations/mass_penalty/cahn_hilliard"

DATASET_ID="results/data/reported/cahn_hilliard/mixture_large.npz"
DATASET_OOD_HIGH="results/data/ood/cahn_hilliard/epsilon_high.npz"
DATASET_OOD_LOW="results/data/ood/cahn_hilliard/epsilon_low.npz"
DATASET_OOD_IC="results/data/ood/cahn_hilliard/initial_conditions.npz"

BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/cahn_hilliard"
MASS_PROJECTION_ROOT="results/evaluations/rollouts/ablations/mass_projection/cahn_hilliard"

LOG_ROOT="results/logs/ablations/mass_penalty/cahn_hilliard"
mkdir -p "${LOG_ROOT}"

write_training_config() {
  local lambda="$1"
  local seed="$2"
  local lambda_slug="lambda_${lambda}"
  local config_dir="${TRAIN_CONFIG_ROOT}/${lambda_slug}"
  local output_dir="${MODEL_ROOT}/${lambda_slug}/seed${seed}"
  local config_path="${config_dir}/seed${seed}.yaml"

  mkdir -p "${config_dir}"

  cat > "${config_path}" <<EOF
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
  prediction_mode: residual

loss:
  data_weight: 1.0
  mass_weight: ${lambda}.0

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

  echo "${config_path}"
}

checkpoint_path_for() {
  local lambda="$1"
  local seed="$2"
  local lambda_slug="lambda_${lambda}"

  # Reuse the already-completed smoke run.
  if [[ "${lambda}" == "10" && "${seed}" == "6102" ]]; then
    local old_checkpoint="${MODEL_ROOT}/lambda_10_seed6102/best_model.pt"
    if [[ -f "${old_checkpoint}" ]]; then
      echo "${old_checkpoint}"
      return
    fi
  fi

  echo "${MODEL_ROOT}/${lambda_slug}/seed${seed}/best_model.pt"
}

train_model_if_needed() {
  local lambda="$1"
  local seed="$2"
  local lambda_slug="lambda_${lambda}"

  local checkpoint
  checkpoint="$(checkpoint_path_for "${lambda}" "${seed}")"

  if [[ -f "${checkpoint}" ]]; then
    echo "Checkpoint exists, skipping training: ${checkpoint}"
    return
  fi

  local config_path
  config_path="$(write_training_config "${lambda}" "${seed}")"

  echo "============================================================"
  echo "Training CH mass penalty model"
  echo "lambda=${lambda}, seed=${seed}"
  echo "config=${config_path}"
  echo "============================================================"

  python scripts/train_fno.py --config "${config_path}" \
    |& tee "${LOG_ROOT}/train_lambda_${lambda}_seed${seed}.log"
}

write_eval_config() {
  local lambda="$1"
  local seed="$2"
  local eval_name="$3"
  local dataset_path="$4"
  local split="$5"

  local lambda_slug="lambda_${lambda}"
  local config_dir="${EVAL_CONFIG_ROOT}/${lambda_slug}/seed${seed}"
  local config_path="${config_dir}/${eval_name}.yaml"
  local checkpoint
  checkpoint="$(checkpoint_path_for "${lambda}" "${seed}")"

  mkdir -p "${config_dir}"

  cat > "${config_path}" <<EOF
dataset_path: ${dataset_path}
checkpoint_path: ${checkpoint}
output_dir: ${ROLLOUT_ROOT}/${lambda_slug}/seed${seed}/${eval_name}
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

  echo "${config_path}"
}

evaluate_model() {
  local lambda="$1"
  local seed="$2"

  local lambda_slug="lambda_${lambda}"

  write_eval_config "${lambda}" "${seed}" "id" "${DATASET_ID}" "test" >/dev/null
  write_eval_config "${lambda}" "${seed}" "ood_epsilon_high" "${DATASET_OOD_HIGH}" "all" >/dev/null
  write_eval_config "${lambda}" "${seed}" "ood_epsilon_low" "${DATASET_OOD_LOW}" "all" >/dev/null
  write_eval_config "${lambda}" "${seed}" "ood_initial_conditions" "${DATASET_OOD_IC}" "all" >/dev/null

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="${EVAL_CONFIG_ROOT}/${lambda_slug}/seed${seed}/${eval_name}.yaml"
    local summary_path="${ROLLOUT_ROOT}/${lambda_slug}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "${summary_path}" ]]; then
      echo "Rollout summary exists, skipping evaluation: ${summary_path}"
      continue
    fi

    echo "============================================================"
    echo "Evaluating CH mass penalty model"
    echo "lambda=${lambda}, seed=${seed}, eval=${eval_name}"
    echo "config=${config_path}"
    echo "============================================================"

    python scripts/evaluate_fno_rollout.py --config "${config_path}" \
      |& tee "${LOG_ROOT}/eval_lambda_${lambda}_seed${seed}_${eval_name}.log"
  done
}

compare_lambda() {
  local lambda="$1"
  local lambda_slug="lambda_${lambda}"

  echo "============================================================"
  echo "Comparing lambda=${lambda} against baseline and mass projection"
  echo "============================================================"

  python scripts/compare_rollout_methods.py \
    --method baseline="${BASELINE_ROOT}" \
    --method mass_projection="${MASS_PROJECTION_ROOT}" \
    --method "mass_penalty_l${lambda}"="${ROLLOUT_ROOT}/${lambda_slug}" \
    --equation cahn_hilliard \
    --reference-method baseline \
    --output-dir "${COMPARISON_ROOT}/${lambda_slug}" \
    |& tee "${LOG_ROOT}/compare_${lambda_slug}.log"
}

compare_full_sweep() {
  echo "============================================================"
  echo "Comparing full mass-penalty lambda sweep"
  echo "============================================================"

  python scripts/compare_rollout_methods.py \
    --method baseline="${BASELINE_ROOT}" \
    --method mass_projection="${MASS_PROJECTION_ROOT}" \
    --method mass_penalty_l1="${ROLLOUT_ROOT}/lambda_1" \
    --method mass_penalty_l10="${ROLLOUT_ROOT}/lambda_10" \
    --method mass_penalty_l100="${ROLLOUT_ROOT}/lambda_100" \
    --equation cahn_hilliard \
    --reference-method baseline \
    --output-dir "${COMPARISON_ROOT}/lambda_sweep_1_10_100" \
    |& tee "${LOG_ROOT}/compare_lambda_sweep_1_10_100.log"
}

for lambda in "${LAMBDA_VALUES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    train_model_if_needed "${lambda}" "${seed}"
    evaluate_model "${lambda}" "${seed}"
  done

  compare_lambda "${lambda}"
done

compare_full_sweep

echo "============================================================"
echo "CH mass penalty sweep complete."
echo "Key output:"
echo "${COMPARISON_ROOT}/lambda_sweep_1_10_100/comparison_report_table.md"
echo "============================================================"