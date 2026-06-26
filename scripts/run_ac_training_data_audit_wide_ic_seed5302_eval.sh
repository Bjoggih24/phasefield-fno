#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for cfg in \
  configs/evaluation/training_data_audit/allen_cahn/wide_ic_512_seed5302/reported_id.yaml \
  configs/evaluation/training_data_audit/allen_cahn/wide_ic_512_seed5302/ood_initial_conditions.yaml
do
  echo "============================================================"
  echo "Evaluating: $cfg"
  echo "============================================================"
  python -u scripts/evaluate_fno_rollout.py --config "$cfg" |& tee "${cfg%.yaml}.log"
done
