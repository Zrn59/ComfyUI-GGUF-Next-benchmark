#!/bin/bash
# 20f (tekken fix) after chain8's main block; then release 16a for the other packs once logs/ok16a exists (set after checking 16a Next).
B=/mnt/nvme-data/gguf-bench; PY=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
cd $B/bench
ts() { date '+%F %T'; }
run() { echo "=== $(ts) $1 ${*:2}"; $PY run_suite.py suites/$1.json "${@:2}" > $B/logs/$1.log 2>&1; echo "    exit $? $(tail -1 $B/logs/$1.log)"; }
echo "=== $(ts) waiting for chain8 main block"; until grep -q "waiting for go16a" $B/logs/chain8.log; do sleep 30; done
run 20f_tekken_fix
run 16a_models --only-groups next__hv15_480p
echo "=== $(ts) waiting for ok16a"; until [ -f $B/logs/ok16a ]; do sleep 30; done
touch $B/logs/go16a
echo "=== $(ts) CHAIN9 DONE (go16a set)"
