#!/bin/bash
# Suites 16-20, part 1: correctness suites that need no new downloads, then (after downloads) the rest.
B=/mnt/nvme-data/gguf-bench; PY=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
cd $B/bench
ts() { date '+%F %T'; }
run() { echo "=== $(ts) $1 ${*:2}"; $PY run_suite.py suites/$1.json "${@:2}" > $B/logs/$1.log 2>&1; echo "    exit $? $(tail -1 $B/logs/$1.log)"; }
run 16c_gguf_versions
run 16b_quants_opts
run 20e_cpu
run 20c_nif00_determinism
echo "=== $(ts) waiting for downloads"; until grep -q "ALL DONE" $B/logs/dl2b.log; do sleep 30; done; grep FAIL $B/logs/dl2b.log
run 20d_encoders
G=$($PY -c "import json;print(' '.join(g['id'] for g in json.load(open('suites/16a_models.json'))['groups'] if g['id'].startswith('next__')))")
run 16a_models --only-groups $G
echo "=== $(ts) CHAIN7 DONE"
