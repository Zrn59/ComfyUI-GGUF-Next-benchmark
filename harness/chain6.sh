#!/usr/bin/env bash
# After chain5: redo 15a group city96__z__r0 (its warm job overlapped with an accidental 15c start), then 15c (NVMe twin of 15a).
B=/mnt/nvme-data/gguf-bench
PY1=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
while kill -0 2657169 2>/dev/null; do sleep 30; done
cd $B/bench
mkdir -p $B/runs_archive/15a_overlap && mv $B/runs/15a_hdd_image/city96__z__r0 $B/runs_archive/15a_overlap/
echo "=== $(date '+%F %T') 15a redo"; $PY1 run_suite.py suites/15a_hdd_image.json > $B/logs/15a_hdd_image_redo.log 2>&1
echo "=== $(date '+%F %T') 15c"; $PY1 run_suite.py suites/15c_nvme_image.json > $B/logs/15c_nvme_image.log 2>&1
echo "=== $(date '+%F %T') CHAIN6 DONE"
