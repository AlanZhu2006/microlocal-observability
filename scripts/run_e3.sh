#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python scripts/check_environment.py
python -m microlocal_observability.e3 \
  --config configs/e3_panel.json \
  --output experiments/results/e3_gsplat \
  --backend gsplat \
  --device cuda \
  "$@"
