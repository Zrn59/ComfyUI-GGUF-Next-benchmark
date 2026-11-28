#!/usr/bin/env bash
# CPU-only, low priority: comparisons for every finished suite.
cd /mnt/nvme-data/gguf-bench/bench
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LPIPS_DEVICE=cpu
for s in "$@"; do echo "=== $(date '+%T') $s"; nice -n 19 /home/zrn59/gguf-bench-venvs/A-analysis/bin/python analyze.py compare $s 2>&1 | grep -v Warn | tail -2; done
