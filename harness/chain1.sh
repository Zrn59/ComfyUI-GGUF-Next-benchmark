#!/usr/bin/env bash
# Chain after suite 01: quality suites first, speed suites once downloads are finished (no disk/network noise).
B=/mnt/nvme-data/gguf-bench
while kill -0 2356730 2>/dev/null; do sleep 20; done
cd $B/bench
./run_all.sh 03_anima_options 04_zimage 10_comfy046 08_env_E2
echo "=== $(date '+%F %T') waiting for downloads to finish"
until grep -q "ALL DONE" $B/logs/download.log; do sleep 60; done
./run_all.sh 02_anima_speed 05_flux 06_wan5b 07a_ltx_encode 07b_ltx_stage1 07c_ltx_stage1_forks 09_flags
echo "=== $(date '+%F %T') CHAIN1 DONE"
