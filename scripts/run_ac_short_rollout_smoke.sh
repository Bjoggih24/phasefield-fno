#!/usr/bin/env bash
set -euo pipefail

# Allen--Cahn short-rollout smoke test:
# Short-rollout training smoke test for Allen--Cahn.
#
# This trains one residual FNO with K=3 short-rollout loss, evaluates standard
# long rollouts, and compares against the existing one-step baseline.

export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED="5102"
ROLLOUT_STEPS="3"
TAG="short_rollout_k${ROLLOUT_STEPS}_seed${SEED}"

DATASET_ID="results/data/reported/allen_cahn/mixture_large.npz"
DATASET_OOD_HIGH="results/data/ood/allen_cahn/epsilon_high.npz"
DATASET_OOD_LOW="results/data/ood/allen_cahn/epsilon_low.npz"
DATASET_OOD_IC="results/data/ood/allen_cahn/initial_conditions.npz"

TRAIN_CONFIG_DIR="configs/training/ablations/short_rollout/allen_cahn/smoke"
EVAL_CONFIG_DIR="configs/evaluation/ablations/short_rollout/allen_cahn/smoke/seed${SEED}"

MODEL_ROOT="results/models/ablations/short_rollout/allen_cahn/smoke/${TAG}"
ROLLOUT_ROOT="results/evaluations/rollouts/ablations/short_rollout/allen_cahn/smoke/${TAG}"
COMPARISON_ROOT="results/evaluations/comparisons/ablations/short_rollout/allen_cahn/smoke/${TAG}"
LOG_ROOT="results/logs/ablations/short_rollout/allen_cahn/smoke/${TAG}"

BASELINE_ROOT="results/evaluations/rollouts/seed_sensitivity/allen_cahn"
PDE_1E6_ROOT="results/evaluations/rollouts/ablations/pde_residual/allen_cahn/pde_1e-6"
GRADIENT_10_ROOT="results/evaluations/rollouts/ablations/gradient_loss/allen_cahn/gradient_10"

mkdir -p "$TRAIN_CONFIG_DIR" "$EVAL_CONFIG_DIR" "$LOG_ROOT"

TRAIN_CONFIG="${TRAIN_CONFIG_DIR}/seed${SEED}_k${ROLLOUT_STEPS}.yaml"

cat > "$TRAIN_CONFIG" <<EOF
dataset_path: ${DATASET_ID}
output_dir: ${MODEL_ROOT}
seed: ${SEED}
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
  gradient_weight: 0.0
  pde_weight: 0.0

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

if [[ ! -f "${MODEL_ROOT}/best_model.pt" ]]; then
  echo "============================================================"
  echo "Training AC short-rollout smoke model"
  echo "seed=${SEED}, rollout_steps=${ROLLOUT_STEPS}"
  echo "============================================================"

  python -u scripts/train_short_rollout_fno.py --config "$TRAIN_CONFIG" \
    |& tee "${LOG_ROOT}/train.log"
else
  echo "Checkpoint exists, skipping training: ${MODEL_ROOT}/best_model.pt"
fi

write_eval_config() {
  local eval_name="$1"
  local dataset_path="$2"
  local split="$3"
  local config_path="${EVAL_CONFIG_DIR}/${eval_name}.yaml"

  cat > "$config_path" <<EOF
dataset_path: ${dataset_path}
checkpoint_path: ${MODEL_ROOT}/best_model.pt
output_dir: ${ROLLOUT_ROOT}/${eval_name}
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
}

write_eval_config "id" "$DATASET_ID" "test"
write_eval_config "ood_epsilon_high" "$DATASET_OOD_HIGH" "all"
write_eval_config "ood_epsilon_low" "$DATASET_OOD_LOW" "all"
write_eval_config "ood_initial_conditions" "$DATASET_OOD_IC" "all"

for eval_name in id ood_epsilon_high ood_epsilon_low ood_initial_conditions; do
  summary_path="${ROLLOUT_ROOT}/${eval_name}/rollout_summary.json"

  if [[ -f "$summary_path" ]]; then
    echo "Rollout summary exists, skipping: $summary_path"
    continue
  fi

  echo "============================================================"
  echo "Evaluating short-rollout smoke model: ${eval_name}"
  echo "============================================================"

  python -u scripts/evaluate_fno_rollout.py \
    --config "${EVAL_CONFIG_DIR}/${eval_name}.yaml" \
    |& tee "${LOG_ROOT}/eval_${eval_name}.log"
done

echo "============================================================"
echo "Comparing short-rollout smoke model"
echo "============================================================"

python -u scripts/compare_rollout_methods.py \
  --method baseline_original_512="${BASELINE_ROOT}" \
  --method gradient_10="${GRADIENT_10_ROOT}" \
  --method pde_1e-6="${PDE_1E6_ROOT}" \
  --method short_rollout_k3_smoke="${ROLLOUT_ROOT}" \
  --equation allen_cahn \
  --reference-method baseline_original_512 \
  --output-dir "${COMPARISON_ROOT}" \
  |& tee "${LOG_ROOT}/compare.log"

echo
echo "Smoke test complete."
echo "Training summary:"
echo "${MODEL_ROOT}/test_metrics_summary.json"
echo
echo "Comparison table:"
echo "${COMPARISON_ROOT}/comparison_report_table.md"
echo
echo "Delta table:"
echo "${COMPARISON_ROOT}/comparison_delta_vs_baseline_original_512.csv"
