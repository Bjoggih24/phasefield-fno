#!/usr/bin/env bash
set -euo pipefail

# Ablation 4: Allen--Cahn data-support ablation.
#
# Scientific question:
#   Is the AC OOD-initial-condition failure caused by insufficient data volume,
#   or by insufficient initial-condition support?
#
# Variants:
#   baseline_original_512:
#     existing seed-sensitivity baseline, trained on reported 512-trajectory data.
#
#   gradient_10:
#     existing Ablation 3 model, trained on reported 512-trajectory data with
#     gradient loss. Included as a loss-shaping comparator.
#
#   same_ic_1024:
#     same IC distribution as original reported data, but 1024 trajectories.
#     seeds 5201, 5202, 5203.
#
#   wide_ic_512:
#     broader IC support, 512 trajectories.
#     seeds 5301, 5302, 5303.

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------------
# Data configs and datasets
# ---------------------------------------------------------------------

SAME_IC_DATA_CONFIG="configs/data/allen_cahn/training_data_audit/mixture_large_1024_same_ic.yaml"
WIDE_IC_DATA_CONFIG="configs/data/allen_cahn/training_data_audit/mixture_wide_ic_512.yaml"

SAME_IC_DATASET="results/data/training_data_audit/allen_cahn/mixture_large_1024_same_ic.npz"
WIDE_IC_DATASET="results/data/training_data_audit/allen_cahn/mixture_wide_ic_512.npz"

REPORTED_ID_DATASET="results/data/reported/allen_cahn/mixture_large.npz"
OOD_HIGH_DATASET="results/data/ood/allen_cahn/epsilon_high.npz"
OOD_LOW_DATASET="results/data/ood/allen_cahn/epsilon_low.npz"
OOD_IC_DATASET="results/data/ood/allen_cahn/initial_conditions.npz"

# ---------------------------------------------------------------------
# Existing comparison roots
# ---------------------------------------------------------------------

BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/allen_cahn"
GRADIENT_10_ROOT="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_10"

# ---------------------------------------------------------------------
# New canonical ablation roots
# ---------------------------------------------------------------------

TRAIN_CONFIG_ROOT="configs/training/ablations/data_support/allen_cahn"
EVAL_CONFIG_ROOT="configs/evaluation/ablations/data_support/allen_cahn"

MODEL_ROOT="results/models/ablations/data_support/allen_cahn"
ROLLOUT_ROOT="results/evaluations/rollouts/ablations/data_support/allen_cahn"
COMPARISON_ROOT="results/evaluations/comparisons/ablations/data_support/allen_cahn"
LOG_ROOT="results/logs/ablations/data_support/allen_cahn"

mkdir -p "$LOG_ROOT"

SAME_IC_SEEDS=("5201" "5202" "5203")
WIDE_IC_SEEDS=("5301" "5302" "5303")

ensure_dataset() {
  local dataset_path="$1"
  local config_path="$2"
  local label="$3"

  if [[ -f "$dataset_path" ]]; then
    echo "Dataset exists, skipping generation: $dataset_path"
    return
  fi

  echo "============================================================"
  echo "Generating ${label} dataset"
  echo "config=${config_path}"
  echo "output=${dataset_path}"
  echo "============================================================"

  python -u scripts/generate_allen_cahn_data.py --config "$config_path" \
    |& tee "${LOG_ROOT}/generate_${label}.log"
}

write_training_config() {
  local variant="$1"
  local seed="$2"
  local dataset_path="$3"

  local config_dir="${TRAIN_CONFIG_ROOT}/${variant}"
  local output_dir="${MODEL_ROOT}/${variant}/seed${seed}"
  local config_path="${config_dir}/seed${seed}.yaml"

  mkdir -p "$config_dir"

  cat > "$config_path" <<EOF
dataset_path: ${dataset_path}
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
  local variant="$1"
  local seed="$2"
  local dataset_path="$3"

  local checkpoint="${MODEL_ROOT}/${variant}/seed${seed}/best_model.pt"

  if [[ -f "$checkpoint" ]]; then
    echo "Checkpoint exists, skipping training: $checkpoint"
    return
  fi

  local config_path
  config_path="$(write_training_config "$variant" "$seed" "$dataset_path")"

  echo "============================================================"
  echo "Training AC data-support model"
  echo "variant=${variant}, seed=${seed}"
  echo "dataset=${dataset_path}"
  echo "config=${config_path}"
  echo "============================================================"

  python -u scripts/train_fno.py --config "$config_path" \
    |& tee "${LOG_ROOT}/train_${variant}_seed${seed}.log"
}

write_eval_config() {
  local variant="$1"
  local seed="$2"
  local eval_name="$3"
  local dataset_path="$4"
  local split="$5"

  local config_dir="${EVAL_CONFIG_ROOT}/${variant}/seed${seed}"
  local config_path="${config_dir}/${eval_name}.yaml"
  local checkpoint="${MODEL_ROOT}/${variant}/seed${seed}/best_model.pt"
  local output_dir="${ROLLOUT_ROOT}/${variant}/seed${seed}/${eval_name}"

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
  local variant="$1"
  local seed="$2"

  write_eval_config "$variant" "$seed" "id" "$REPORTED_ID_DATASET" "test" >/dev/null
  write_eval_config "$variant" "$seed" "ood_epsilon_high" "$OOD_HIGH_DATASET" "all" >/dev/null
  write_eval_config "$variant" "$seed" "ood_epsilon_low" "$OOD_LOW_DATASET" "all" >/dev/null
  write_eval_config "$variant" "$seed" "ood_initial_conditions" "$OOD_IC_DATASET" "all" >/dev/null

  for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
    local config_path="${EVAL_CONFIG_ROOT}/${variant}/seed${seed}/${eval_name}.yaml"
    local summary_path="${ROLLOUT_ROOT}/${variant}/seed${seed}/${eval_name}/rollout_summary.json"

    if [[ -f "$summary_path" ]]; then
      echo "Rollout summary exists, skipping evaluation: $summary_path"
      continue
    fi

    echo "============================================================"
    echo "Evaluating AC data-support model"
    echo "variant=${variant}, seed=${seed}, eval=${eval_name}"
    echo "config=${config_path}"
    echo "============================================================"

    python -u scripts/evaluate_fno_rollout.py --config "$config_path" \
      |& tee "${LOG_ROOT}/eval_${variant}_seed${seed}_${eval_name}.log"
  done
}

compare_data_support() {
  echo "============================================================"
  echo "Comparing AC data-support ablation"
  echo "============================================================"

  if [[ ! -d "$BASELINE_ROOT" ]]; then
    echo "Missing baseline rollout root: $BASELINE_ROOT" >&2
    exit 1
  fi

  if [[ ! -d "$GRADIENT_10_ROOT" ]]; then
    echo "Missing gradient_10 rollout root: $GRADIENT_10_ROOT" >&2
    echo "Run the fixed AC gradient-loss sweep before this comparison." >&2
    exit 1
  fi

  python -u scripts/compare_rollout_methods.py \
    --method baseline_original_512="${BASELINE_ROOT}" \
    --method gradient_10="${GRADIENT_10_ROOT}" \
    --method same_ic_1024="${ROLLOUT_ROOT}/same_ic_1024" \
    --method wide_ic_512="${ROLLOUT_ROOT}/wide_ic_512" \
    --equation allen_cahn \
    --reference-method baseline_original_512 \
    --output-dir "${COMPARISON_ROOT}/support_sweep_original512_same1024_wide512" \
    |& tee "${LOG_ROOT}/compare_support_sweep_original512_same1024_wide512.log"
}

echo "============================================================"
echo "Ablation 4: AC data-support ablation"
echo "============================================================"

ensure_dataset "$SAME_IC_DATASET" "$SAME_IC_DATA_CONFIG" "same_ic_1024"
ensure_dataset "$WIDE_IC_DATASET" "$WIDE_IC_DATA_CONFIG" "wide_ic_512"

echo "============================================================"
echo "Training/evaluating same_ic_1024"
echo "============================================================"
for seed in "${SAME_IC_SEEDS[@]}"; do
  train_model_if_needed "same_ic_1024" "$seed" "$SAME_IC_DATASET"
  evaluate_model "same_ic_1024" "$seed"
done

echo "============================================================"
echo "Training/evaluating wide_ic_512"
echo "============================================================"
for seed in "${WIDE_IC_SEEDS[@]}"; do
  train_model_if_needed "wide_ic_512" "$seed" "$WIDE_IC_DATASET"
  evaluate_model "wide_ic_512" "$seed"
done

compare_data_support

echo "============================================================"
echo "AC data-support ablation complete."
echo
echo "Main table:"
echo "${COMPARISON_ROOT}/support_sweep_original512_same1024_wide512/comparison_report_table.md"
echo
echo "Delta table:"
echo "${COMPARISON_ROOT}/support_sweep_original512_same1024_wide512/comparison_delta_vs_baseline_original_512.csv"
echo "============================================================"