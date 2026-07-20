#!/usr/bin/env bash
set -euo pipefail

# Allen--Cahn PDE-residual loss study:
# Allen--Cahn residual FNO with continuous PDE residual loss.
#
# Sweep:
#   pde_weight in {1e-8, 1e-7, 1e-6}
#   seeds in {5101, 5102, 5103}

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS=("5101" "5102" "5103")
PDE_WEIGHTS=("1.0e-8" "1.0e-7" "1.0e-6")
PDE_TAGS=("pde_1e-8" "pde_1e-7" "pde_1e-6")

DATASET_ID="results/data/reported/allen_cahn/mixture_large.npz"
DATASET_OOD_HIGH="results/data/ood/allen_cahn/epsilon_high.npz"
DATASET_OOD_LOW="results/data/ood/allen_cahn/epsilon_low.npz"
DATASET_OOD_IC="results/data/ood/allen_cahn/initial_conditions.npz"

TRAIN_CONFIG_ROOT="configs/training/ablations/pde_residual/allen_cahn"
EVAL_CONFIG_ROOT="configs/evaluation/ablations/pde_residual/allen_cahn"

MODEL_ROOT="results/models/ablations/pde_residual/allen_cahn"
ROLLOUT_ROOT="results/evaluations/rollouts/ablations/pde_residual/allen_cahn"
COMPARISON_ROOT="results/evaluations/comparisons/ablations/pde_residual/allen_cahn"
LOG_ROOT="results/logs/ablations/pde_residual/allen_cahn"

BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/allen_cahn"
GRADIENT_10_ROOT="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_10"

mkdir -p "$LOG_ROOT"

write_training_config() {
  local seed="$1"
  local pde_weight="$2"
  local tag="$3"

  local config_dir="${TRAIN_CONFIG_ROOT}/${tag}"
  local output_dir="${MODEL_ROOT}/${tag}/seed${seed}"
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
  prediction_mode: residual

loss:
  data_weight: 1.0
  mass_weight: 0.0
  gradient_weight: 0.0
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
  local seed="$1"
  local pde_weight="$2"
  local tag="$3"

  local checkpoint="${MODEL_ROOT}/${tag}/seed${seed}/best_model.pt"

  if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint exists, skipping training: $checkpoint"
    return
  fi

  local config_path
  config_path="$(write_training_config "$seed" "$pde_weight" "$tag")"

  echo "============================================================"
  echo "Training AC PDE residual model"
  echo "tag=${tag}, seed=${seed}, pde_weight=${pde_weight}"
  echo "============================================================"

  mkdir -p "${LOG_ROOT}/${tag}"
  python -u scripts/train_fno.py --config "$config_path" \
    |& tee "${LOG_ROOT}/${tag}/train_seed${seed}.log"
}

write_eval_config() {
  local seed="$1"
  local tag="$2"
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
  local seed="$1"
  local tag="$2"

  write_eval_config "$seed" "$tag" "id" "$DATASET_ID" "test" >/dev/null
  write_eval_config "$seed" "$tag" "ood_epsilon_high" "$DATASET_OOD_HIGH" "all" >/dev/null
  write_eval_config "$seed" "$tag" "ood_epsilon_low" "$DATASET_OOD_LOW" "all" >/dev/null
  write_eval_config "$seed" "$tag" "ood_initial_conditions" "$DATASET_OOD_IC" "all" >/dev/null

  mkdir -p "${LOG_ROOT}/${tag}"

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="${EVAL_CONFIG_ROOT}/${tag}/seed${seed}/${eval_name}.yaml"
    local summary_path="${ROLLOUT_ROOT}/${tag}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "$summary_path" ]]; then
      echo "Rollout summary exists, skipping evaluation: $summary_path"
      continue
    fi

    echo "============================================================"
    echo "Evaluating AC PDE residual model"
    echo "tag=${tag}, seed=${seed}, eval=${eval_name}"
    echo "============================================================"

    python -u scripts/evaluate_fno_rollout.py --config "$config_path" \
      |& tee "${LOG_ROOT}/${tag}/eval_seed${seed}_${eval_name}.log"
  done
}

compare_methods() {
  echo "============================================================"
  echo "Comparing AC PDE residual sweep"
  echo "============================================================"

  python -u scripts/compare_rollout_methods.py \
    --method baseline_original_512="${BASELINE_ROOT}" \
    --method gradient_10="${GRADIENT_10_ROOT}" \
    --method pde_1e-8="${ROLLOUT_ROOT}/pde_1e-8" \
    --method pde_1e-7="${ROLLOUT_ROOT}/pde_1e-7" \
    --method pde_1e-6="${ROLLOUT_ROOT}/pde_1e-6" \
    --equation allen_cahn \
    --reference-method baseline_original_512 \
    --output-dir "${COMPARISON_ROOT}/pde_weight_sweep_1e-8_1e-7_1e-6" \
    |& tee "${LOG_ROOT}/compare_pde_weight_sweep.log"
}

for i in "${!PDE_WEIGHTS[@]}"; do
  pde_weight="${PDE_WEIGHTS[$i]}"
  tag="${PDE_TAGS[$i]}"

  for seed in "${SEEDS[@]}"; do
    train_model_if_needed "$seed" "$pde_weight" "$tag"
    evaluate_model "$seed" "$tag"
  done
done

compare_methods

echo "============================================================"
echo "AC PDE residual ablation complete."
echo
echo "Main table:"
echo "${COMPARISON_ROOT}/pde_weight_sweep_1e-8_1e-7_1e-6/comparison_report_table.md"
echo
echo "Delta table:"
echo "${COMPARISON_ROOT}/pde_weight_sweep_1e-8_1e-7_1e-6/comparison_delta_vs_baseline_original_512.csv"
echo "============================================================"
