#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for cfg in \
  configs/training/allen_cahn/seed_sensitivity/residual_fno_seed5102.yaml \
  configs/training/allen_cahn/seed_sensitivity/residual_fno_seed5103.yaml \
  configs/training/cahn_hilliard/seed_sensitivity/residual_fno_seed6103.yaml \
  configs/training/cahn_hilliard/seed_sensitivity/residual_fno_seed6104.yaml
do
  echo "============================================================"
  echo "Training: $cfg"
  echo "============================================================"
  python -u scripts/train_fno.py --config "$cfg" |& tee "${cfg%.yaml}.log"
done
