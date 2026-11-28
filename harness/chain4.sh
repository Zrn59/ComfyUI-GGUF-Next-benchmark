#!/usr/bin/env bash
# After chain3: 03 text-encoder jobs (id collision fixed) and the determinism suite.
B=/mnt/nvme-data/gguf-bench
PY1=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
cd $B/bench
echo "=== $(date '+%F %T') 03 te jobs"; $PY1 run_suite.py suites/03_anima_options.json > $B/logs/03_te_rerun.log 2>&1
echo "=== $(date '+%F %T') 11"; $PY1 run_suite.py suites/11_determinism.json > $B/logs/11_determinism.log 2>&1
echo "=== $(date '+%F %T') CHAIN4 DONE"
echo "=== $(date '+%F %T') microbench re-run with the numpy fallback timed (city96/leejet/blepping/molbal)"
for spec in "E1 city96" "E1 leejet" "E1 blepping_fix" "E1 molbal" "E2 city96"; do
  set -- $spec; py=$PY1; [ $1 = E2 ] && py=/home/zrn59/gguf-bench-venvs/E2-torch2.9.1-cu128/bin/python
  $py microbench_dequant.py $2 $B/reports/microbench/${1}_$2.json > $B/logs/mb_${1}_$2.log 2>&1 || echo "  FAILED $spec"
done
echo "=== $(date '+%F %T') CHAIN4 MB DONE"
