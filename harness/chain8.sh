#!/bin/bash
# Suites 16-20, part 2: everything else. 16a for the other packs goes last (builders checked on the Next results first).
B=/mnt/nvme-data/gguf-bench; PY=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
cd $B/bench
ts() { date '+%F %T'; }
run() { echo "=== $(ts) $1 ${*:2}"; $PY run_suite.py suites/$1.json "${@:2}" > $B/logs/$1.log 2>&1; echo "    exit $? $(tail -1 $B/logs/$1.log)"; }
echo "=== $(ts) waiting for chain7"; until grep -q "CHAIN7 DONE" $B/logs/chain7.log; do sleep 30; done
run 18a_lora
run 17b_switch
run 17c_small_ram
run 20b_flux_ref
run 20a_speed_rounds
run 17d_hdd_fs_image
run 17e_hdd_fs_video
run 18b_minimax_full_forks
run 17a_wan14b
run 16d_ltx_full
echo "=== $(ts) waiting for go16a flag"; until [ -f $B/logs/go16a ]; do sleep 30; done
G=$($PY -c "import json;print(' '.join(g['id'] for g in json.load(open('suites/16a_models.json'))['groups'] if not g['id'].startswith('next__')))")
run 16a_models --only-groups $G
echo "=== $(ts) CHAIN8 DONE"
