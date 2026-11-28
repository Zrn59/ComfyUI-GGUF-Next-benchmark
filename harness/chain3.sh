#!/usr/bin/env bash
# After chain2: LTX stage-1 re-run with the fixed latent saving (07b, 07c + Next GGUF_RELEASE_MMAP=1 control).
B=/mnt/nvme-data/gguf-bench
PY1=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
cd $B/bench
echo "=== $(date '+%F %T') 07b"; $PY1 run_suite.py suites/07b_ltx_stage1.json --force > $B/logs/07b_ltx_stage1_rerun.log 2>&1
echo "=== $(date '+%F %T') 07c"; $PY1 run_suite.py suites/07c_ltx_stage1_forks.json --force > $B/logs/07c_ltx_stage1_forks_rerun.log 2>&1
echo "=== $(date '+%F %T') CHAIN3 DONE"
