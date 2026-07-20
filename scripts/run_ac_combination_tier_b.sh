#!/usr/bin/env bash
set -euo pipefail

# Interaction combination-candidate sweep for Allen--Cahn.
#
# Models:
#   1. wide_ic_512  + short_rollout_k3 + pde_1e-6
#   2. wide_ic_512  + short_rollout_k3 + gradient_10
#   3. original_512 + short_rollout_k3 + gradient_10 + pde_1e-6
#
# Default seeds:
#   5101, 5102, 5103
#
# Override seeds with:
#   SEEDS_OVERRIDE="5102" bash scripts/run_ac_combination_tier_b.sh

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${SEEDS_OVERRIDE:-}" ]]; then
  read -r -a SEEDS <<< "$SEEDS_OVERRIDE"
else
  SEEDS=("5101" "5102" "5103")
fi

ROLLOUT_STEPS="3"

DATASET_ID="results/data/reported/allen_cahn/mixture_large.npz"
DATASET_WIDE_IC="results/data/training_data_audit/allen_cahn/mixture_wide_ic_512.npz"

DATASET_EVAL_ID="results/data/reported/allen_cahn/mixture_large.npz"
DATASET_OOD_HIGH="results/data/ood/allen_cahn/epsilon_high.npz"
DATASET_OOD_LOW="results/data/ood/allen_cahn/epsilon_low.npz"
DATASET_OOD_IC="results/data/ood/allen_cahn/initial_conditions.npz"

TRAIN_CONFIG_ROOT="configs/training/ablations/combined/allen_cahn/tier_b"
EVAL_CONFIG_ROOT="configs/evaluation/ablations/combined/allen_cahn/tier_b"

MODEL_ROOT="results/models/ablations/combined/allen_cahn/tier_b"
ROLLOUT_ROOT="results/evaluations/rollouts/ablations/combined/allen_cahn/tier_b"
COMPARISON_ROOT="results/evaluations/comparisons/ablations/combined/allen_cahn/tier_b"
LOG_ROOT="results/logs/ablations/combined/allen_cahn/tier_b"

BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/allen_cahn"
GRADIENT_10_ROOT="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_10"
PDE_1E6_ROOT="results/evaluations/rollouts/ablations/pde_residual/allen_cahn/pde_1e-6"
SHORT_K3_ROOT="results/evaluations/rollouts/ablations/short_rollout/allen_cahn/short_rollout_k3"
PRIMARY_COMBINATION_ROOT="results/evaluations/rollouts/ablations/combined/allen_cahn/tier_a"

mkdir -p \
  "$TRAIN_CONFIG_ROOT" \
  "$EVAL_CONFIG_ROOT" \
  "$MODEL_ROOT" \
  "$ROLLOUT_ROOT" \
  "$COMPARISON_ROOT" \
  "$LOG_ROOT"

find_existing_root() {
  for path in "$@"; do
    if [[ -d "$path" ]]; then
      echo "$path"
      return 0
    fi
  done
  return 1
}

WIDE_IC_ROOT="$(find_existing_root \
  "results/evaluations/rollouts/training_data_audit/allen_cahn/wide_ic_512" \
  "results/evaluations/rollouts/training_data_audit/allen_cahn/mixture_wide_ic_512" \
  "results/evaluations/rollouts/ablations/data_support/allen_cahn/wide_ic_512" \
  "results/evaluations/rollouts/ablations/data_support/allen_cahn/mixture_wide_ic_512" \
  || true)"

TAGS=(
  "wide_ic_k3_pde_1e-6"
  "wide_ic_k3_gradient_10"
  "original_k3_gradient_10_pde_1e-6"
)

TRAIN_DATASETS=(
  "$DATASET_WIDE_IC"
  "$DATASET_WIDE_IC"
  "$DATASET_ID"
)

GRADIENT_WEIGHTS=(
  "0.0"
  "10.0"
  "10.0"
)

PDE_WEIGHTS=(
  "1.0e-6"
  "0.0"
  "1.0e-6"
)

write_training_config() {
  local tag="$1"
  local seed="$2"
  local dataset_path="$3"
  local gradient_weight="$4"
  local pde_weight="$5"

  local config_dir="${TRAIN_CONFIG_ROOT}/${tag}"
  local output_dir="${MODEL_ROOT}/${tag}/seed${seed}"
  local config_path="${config_dir}/seed${seed}.yaml"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${dataset_path}
output_dir: ${output_dir}
seed: ${seed}
device: auto

training:
  batch_size: 16
  n_epochs: 200
  learning_rate: 0.0003
  weight_decay: 0.0001
  shuffle_train: true
  num_workers: 0
  prediction_mode: residual

rollout:
  steps: ${ROLLOUT_STEPS}

loss:
  data_weight: 1.0
  mass_weight: 0.0
  gradient_weight: ${gradient_weight}
  pde_weight: ${pde_weight}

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
  local tag="$1"
  local seed="$2"
  local dataset_path="$3"
  local gradient_weight="$4"
  local pde_weight="$5"

  local checkpoint="${MODEL_ROOT}/${tag}/seed${seed}/best_model.pt"

  if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint exists, skipping training: $checkpoint"
    return
  fi

  local config_path
  config_path="$(write_training_config "$tag" "$seed" "$dataset_path" "$gradient_weight" "$pde_weight")"

  echo "============================================================"
  echo "Training interaction-candidate AC combination"
  echo "tag=${tag}, seed=${seed}, gradient_weight=${gradient_weight}, pde_weight=${pde_weight}"
  echo "dataset=${dataset_path}"
  echo "============================================================"

  mkdir -p "${LOG_ROOT}/${tag}"
  python -u scripts/train_short_rollout_fno.py --config "$config_path" \
    |& tee "${LOG_ROOT}/${tag}/train_seed${seed}.log"
}

write_eval_config() {
  local tag="$1"
  local seed="$2"
  local eval_name="$3"
  local dataset_path="$4"
  local split="$5"

  local config_dir="${EVAL_CONFIG_ROOT}/${tag}/seed${seed}"
  local config_path="${config_dir}/${eval_name}.yaml"
  local checkpoint="${MODEL_ROOT}/${tag}/seed${seed}/best_model.pt"
  local output_dir="${ROLLOUT_ROOT}/${tag}/seed${seed}/${eval_name}"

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
  local tag="$1"
  local seed="$2"

  write_eval_config "$tag" "$seed" "id" "$DATASET_EVAL_ID" "test" >/dev/null
  write_eval_config "$tag" "$seed" "ood_epsilon_high" "$DATASET_OOD_HIGH" "all" >/dev/null
  write_eval_config "$tag" "$seed" "ood_epsilon_low" "$DATASET_OOD_LOW" "all" >/dev/null
  write_eval_config "$tag" "$seed" "ood_initial_conditions" "$DATASET_OOD_IC" "all" >/dev/null

  mkdir -p "${LOG_ROOT}/${tag}"

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="${EVAL_CONFIG_ROOT}/${tag}/seed${seed}/${eval_name}.yaml"
    local summary_path="${ROLLOUT_ROOT}/${tag}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "$summary_path" ]]; then
      echo "Rollout summary exists, skipping evaluation: $summary_path"
      continue
    fi

    echo "============================================================"
    echo "Evaluating interaction-candidate AC combination"
    echo "tag=${tag}, seed=${seed}, eval=${eval_name}"
    echo "============================================================"

    python -u scripts/evaluate_fno_rollout.py --config "$config_path" \
      |& tee "${LOG_ROOT}/${tag}/eval_seed${seed}_${eval_name}.log"
  done
}

compare_methods() {
  echo "============================================================"
  echo "Comparing interaction AC combination candidates"
  echo "============================================================"

  METHOD_ARGS=(
    --method "baseline_original_512=${BASELINE_ROOT}"
    --method "gradient_10=${GRADIENT_10_ROOT}"
    --method "pde_1e-6=${PDE_1E6_ROOT}"
    --method "short_rollout_k3=${SHORT_K3_ROOT}"
    --method "wide_ic_k3_pde_1e-6=${ROLLOUT_ROOT}/wide_ic_k3_pde_1e-6"
    --method "wide_ic_k3_gradient_10=${ROLLOUT_ROOT}/wide_ic_k3_gradient_10"
    --method "original_k3_gradient_10_pde_1e-6=${ROLLOUT_ROOT}/original_k3_gradient_10_pde_1e-6"
  )

  if [[ -d "${PRIMARY_COMBINATION_ROOT}/wide_ic_k3" ]]; then
    METHOD_ARGS+=(--method "wide_ic_k3=${PRIMARY_COMBINATION_ROOT}/wide_ic_k3")
  fi

  if [[ -d "${PRIMARY_COMBINATION_ROOT}/original_k3_gradient_10" ]]; then
    METHOD_ARGS+=(--method "original_k3_gradient_10=${PRIMARY_COMBINATION_ROOT}/original_k3_gradient_10")
  fi

  if [[ -d "${PRIMARY_COMBINATION_ROOT}/original_k3_pde_1e-6" ]]; then
    METHOD_ARGS+=(--method "original_k3_pde_1e-6=${PRIMARY_COMBINATION_ROOT}/original_k3_pde_1e-6")
  fi

  if [[ -n "$WIDE_IC_ROOT" ]]; then
    METHOD_ARGS+=(--method "wide_ic_512=${WIDE_IC_ROOT}")
  fi

  python -u scripts/compare_rollout_methods.py \
    "${METHOD_ARGS[@]}" \
    --equation allen_cahn \
    --reference-method baseline_original_512 \
    --output-dir "${COMPARISON_ROOT}/tier_b_combinations" \
    |& tee "${LOG_ROOT}/compare_tier_b_combinations.log"
}

for i in "${!TAGS[@]}"; do
  tag="${TAGS[$i]}"
  dataset_path="${TRAIN_DATASETS[$i]}"
  gradient_weight="${GRADIENT_WEIGHTS[$i]}"
  pde_weight="${PDE_WEIGHTS[$i]}"

  for seed in "${SEEDS[@]}"; do
    train_model_if_needed "$tag" "$seed" "$dataset_path" "$gradient_weight" "$pde_weight"
    evaluate_model "$tag" "$seed"
  done
done

compare_methods

echo "============================================================"
echo "Interaction AC combination-candidate sweep complete."
echo
echo "Main table:"
echo "${COMPARISON_ROOT}/tier_b_combinations/comparison_report_table.md"
echo
echo "Delta table:"
echo "${COMPARISON_ROOT}/tier_b_combinations/comparison_delta_vs_baseline_original_512.csv"
echo "============================================================"
