#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for cfg in \
  configs/data/allen_cahn/training_data_audit/mixture_large_1024_same_ic.yaml \
  configs/data/allen_cahn/training_data_audit/mixture_wide_ic_512.yaml
do
  echo "============================================================"
  echo "Generating: $cfg"
  echo "============================================================"
  python -u scripts/generate_allen_cahn_data.py --config "$cfg" \
    |& tee "${cfg%.yaml}.log"
done
