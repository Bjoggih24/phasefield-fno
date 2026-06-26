#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for cfg in \
  configs/training/allen_cahn/training_data_audit/residual_fno_same_ic_1024_seed5201.yaml \
  configs/training/allen_cahn/training_data_audit/residual_fno_wide_ic_512_seed5301.yaml
do
  echo "============================================================"
  echo "Training: $cfg"
  echo "============================================================"
  python -u scripts/train_fno.py --config "$cfg" |& tee "${cfg%.yaml}.log"
done
