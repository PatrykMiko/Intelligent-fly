#!/usr/bin/env bash
# Uruchamia config dla ziaren 0..4. Użycie: bash experiments/run_seeds.sh gru [--set] klucz=wartość ...
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo "Użycie: bash experiments/run_seeds.sh CONFIG [--set] klucz=wartość ..." >&2
  exit 2
fi
name="$1"; shift
if [[ ${1:-} == --set ]]; then
  shift
fi
for override in "$@"; do
  if [[ "$override" != *=* || "$override" == --* || "$override" == seed=* ]]; then
    echo "Niepoprawne nadpisanie: $override (ziarna 0..4 ustawia skrypt)." >&2
    exit 2
  fi
done
for seed in 0 1 2 3 4; do
  python -m train.train --config "experiments/configs/${name}.yaml" --set "$@" "seed=$seed"
done
