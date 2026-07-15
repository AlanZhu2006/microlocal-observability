#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "E3 v2 must start from a clean protocol commit." >&2
  git status --short >&2
  exit 1
fi

if [[ -e experiments/results/e3_v2_vjp/result.json ]]; then
  echo "E3 v2 formal result already exists; the protocol permits exactly one run." >&2
  exit 1
fi

python scripts/check_environment.py
python -m microlocal_observability.e3_v2 \
  --config configs/e3_v2_vjp.json \
  --output experiments/results/e3_v2_vjp \
  --device cuda
