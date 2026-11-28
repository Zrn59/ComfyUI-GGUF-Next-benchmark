#!/usr/bin/env bash
# 14: full MiniMax H3 template run with the turbo LoRA; 15a/15b: models on the slow HDD (waits for the copy to finish).
B=/mnt/nvme-data/gguf-bench
PY1=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
cd $B/bench
echo "=== $(date '+%F %T') 14"; $PY1 run_suite.py suites/14_minimax_full.json > $B/logs/14_minimax_full.log 2>&1
while [ ! -f /run/media/zrn59/MyFiles/gguf-bench-hdd/LTX-2.5-Distilled-Q4_K_M.gguf ]; do sleep 30; done
sync
echo "=== $(date '+%F %T') 15a"; $PY1 run_suite.py suites/15a_hdd_image.json > $B/logs/15a_hdd_image.log 2>&1
echo "=== $(date '+%F %T') 15b"; $PY1 run_suite.py suites/15b_hdd_video.json > $B/logs/15b_hdd_video.log 2>&1
echo "=== $(date '+%F %T') CHAIN5 DONE"
