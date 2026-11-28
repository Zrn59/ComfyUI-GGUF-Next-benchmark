#!/usr/bin/env bash
# Runs the remaining suites one after another (the GPU is used by one suite at a time).
B=/mnt/nvme-data/gguf-bench
PY=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
cd $B/bench
for s in "$@"; do
  echo "=== $(date '+%F %T') suite $s"
  $PY wait_models.py suites/$s.json
  $PY run_suite.py suites/$s.json > $B/logs/$s.log 2>&1
  echo "=== $(date '+%F %T') done $s ($(grep -c ' ok ' $B/logs/$s.log) ok, $(grep -cE '\] (error|missing_nodes|server_died|timeout|rejected)' $B/logs/$s.log) failed)"
done
