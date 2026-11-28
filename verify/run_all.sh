#!/usr/bin/env bash
# Runs every check of the package. Needs Python 3.9+, numpy and Pillow (pip install numpy pillow).
# Exit code 0 = everything agrees. Add --checksums to also re-hash all ~6 GB against CHECKSUMS.sha256.
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" verify/verify_outputs.py "$@" | tail -n 2
for s in verify_claims verify_numbers verify_tables verify_quality verify_forks; do
  echo "== $s"
  "$PY" verify/$s.py | grep -E "^TOTAL|agree|differ|checks:|claims:|identical in|analysis tables"
done
echo "== all checks passed"
