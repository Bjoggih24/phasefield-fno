#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for cfg in \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6103/id.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6103/ood_epsilon_low.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6103/ood_epsilon_high.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6103/ood_initial_conditions.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6104/id.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6104/ood_epsilon_low.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6104/ood_epsilon_high.yaml \
  configs/evaluation/ablations/mass_projection/cahn_hilliard/seed6104/ood_initial_conditions.yaml
do
  echo "============================================================"
  echo "Evaluating mass projection: $cfg"
  echo "============================================================"
  python -u scripts/evaluate_fno_rollout.py --config "$cfg" \
    |& tee "${cfg%.yaml}.log"
done
