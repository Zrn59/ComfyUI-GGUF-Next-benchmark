#!/usr/bin/env bash
# After chain1: re-runs of groups that failed for environment reasons / were added later, then the
# dequant micro-benchmark and GGUF-Next's own pytest suite. Logs: logs/chain2.log + per-step logs.
B=/mnt/nvme-data/gguf-bench
PY1=/home/zrn59/gguf-bench-venvs/E1-torch2.12.1-cu132/bin/python
PY2=/home/zrn59/gguf-bench-venvs/E2-torch2.9.1-cu128/bin/python
CH=${1:-}
[ -n "$CH" ] && while kill -0 "$CH" 2>/dev/null; do sleep 30; done
cd $B/bench
ts() { date '+%F %T'; }

echo "=== $(ts) 01: chriscole re-run (E1chris torchaudio fixed), blepping_fix/_tri, molbal_nokq"
$PY1 run_suite.py suites/01_anima_quality.json --only-groups chriscole --force > $B/logs/01b_rerun.log 2>&1
$PY1 run_suite.py suites/01_anima_quality.json --only-groups blepping_fix blepping_tri molbal_nokq >> $B/logs/01b_rerun.log 2>&1
echo "=== $(ts) 03: new groups"
$PY1 run_suite.py suites/03_anima_options.json --only-groups blepping_fix blepping_tri chriscole >> $B/logs/01b_rerun.log 2>&1

echo "=== $(ts) microbench"
mkdir -p $B/reports/microbench
for spec in "E1 city96" "E1 next" "E1 next --compile" "E1 blepping_fix" "E1 blepping_fix --compile" "E1 nif00" "E1 molbal" "E1 leejet" \
            "E2 city96" "E2 next" "E2 next --compile"; do
  set -- $spec; env=$1; pack=$2; c=${3:-}
  py=$PY1; [ $env = E2 ] && py=$PY2
  out=$B/reports/microbench/${env}_${pack}${c:+_compile}.json
  echo "--- $(ts) $spec"
  $py microbench_dequant.py $pack $out $c > $B/logs/mb_${env}_${pack}${c:+_compile}.log 2>&1 || echo "    FAILED (see log)"
done

echo "=== $(ts) GGUF-Next pytest"
SHA=$($PY1 -c "import json;print(json.load(open('config.json'))['packs']['next']['sha'])")
for env in E1 E2; do
  d=$B/pytest_next/$env; rm -rf $d; mkdir -p $B/pytest_next
  git clone -q --shared $B/src/Zrn59-ComfyUI-GGUF-Next $d && git -C $d checkout -q $SHA
  py=$PY1; [ $env = E2 ] && py=$PY2
  (cd $d && GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1 COMFYUI_PATH=$B/src/ComfyUI-src PYTHONPATH=$B/tools_pylib/pytest \
     $py -m pytest -v -rA --junitxml=$B/reports/pytest_next_$env.xml > $B/logs/pytest_next_$env.log 2>&1); echo "    $env exit $?: $(tail -1 $B/logs/pytest_next_$env.log)"
  (cd $d && PYTHONPATH=$B/tools_pylib/pytest $py -m pytest -q > $B/logs/pytest_next_${env}_cpu.log 2>&1); echo "    $env cpu-only exit $?: $(tail -1 $B/logs/pytest_next_${env}_cpu.log)"
done
echo "=== $(ts) CHAIN2 DONE"
