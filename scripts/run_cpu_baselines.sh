#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python experiments/e0_phase_observability.py
python experiments/e1_alpha_renderer_jacobian.py
python experiments/e2_deformation_modes.py
