#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ -d "frozen_prediction_bundle" ]; then
  python3 src/recompute_primary_stats.py
else
  echo "Info: frozen_prediction_bundle/ not present (public aggregate-only release); skipping patient-level recomputation."
fi
python3 src/build_main_tables.py
python3 src/build_figure2.py
python3 src/build_supplementary.py
python3 src/audit_package.py
python3 src/build_sha256.py
python3 src/verify_package_sha256.py
