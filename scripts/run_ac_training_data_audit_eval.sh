#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

find configs/evaluation/training_data_audit/allen_cahn -name "*.yaml" | sort | while read -r cfg
do
  echo "============================================================"
  echo "Evaluating: $cfg"
  echo "============================================================"
  python -u scripts/evaluate_fno_rollout.py --config "$cfg" |& tee "${cfg%.yaml}.log"
done
