#!/bin/bash
# After chain8: re-runs sized for 4 GB (Wan 14B 33 frames, LTX full with 256 tiles). Finished jobs are skipped by run_suite.
B=/mnt/nvme-data/gguf-bench; PY=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
cd $B/bench
ts() { date '+%F %T'; }
run() { echo "=== $(ts) $1 ${*:2}"; $PY run_suite.py suites/$1.json "${@:2}" > $B/logs/$1.r2.log 2>&1; echo "    exit $? $(tail -1 $B/logs/$1.r2.log)"; }
echo "=== $(ts) waiting for chain8"; until grep -q "CHAIN8 DONE" $B/logs/chain8.log; do sleep 30; done
run 17a_wan14b
run 16d_ltx_full
echo "=== $(ts) CHAIN10 DONE"
