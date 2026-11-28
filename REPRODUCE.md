# Verification and reproduction

**English** · [Русский](ru/REPRODUCE.md)

[← Back to contents](README.md)

Everything the report is built on is in this package: the workflow of every job, the raw outputs (PNG, latents, videos), the timing and memory of every step, server logs, the harness code, the analysis tables. No claim has to be taken on trust: it can be checked against the data in the package (levels 1–3 below, no GPU and no models needed) or rerun (level 4).

- [Package layout](#package-layout)
- [Level 1. Data integrity](#level-1-data-integrity)
- [Level 2. The main claim: Next == city96](#level-2-the-main-claim-next--city96)
- [Level 3. The numbers in the report](#level-3-the-numbers-in-the-report)
- [Level 4. Rerun a job](#level-4-rerun-a-job)
- [How to find the data behind any line of the report](#how-to-find-the-data-behind-any-line-of-the-report)
- [Compare a new fork](#compare-a-new-fork)
- [Test the fixes on your own Next install](#test-the-fixes-on-your-own-next-install)

## Package layout

```
README.md, METHODOLOGY.md, MODELS.md, SUITES.md, RESULTS.md, ISSUES.md, CLAIMS.md, REPRODUCE.md, LICENSE.md
ru/                           the same documents in Russian
models.tsv                    all 119 model files: size, sha256, source, suites
patches/                      two patches to Next (git am)
CHECKSUMS.sha256              sha256 of every file of the package
verify/                       verification scripts (stdlib + numpy + Pillow only)
  verify_outputs.py           level 1: outputs against the sha256 in result.json, workflows against job.json, CHECKSUMS
  verify_claims.py            level 2: Next against city96 by pixels and tensors, recomputes 268/269 and 91/91
  verify_forks.py             level 2: claims about the forks, determinism, HDD
  verify_numbers.py           level 3: every number of the README "Key numbers" table from result.json
  verify_tables.py            level 3: every cell of the speed, memory and microbenchmark tables in RESULTS
  verify_quality.py           level 3: the quality tables (PSNR recomputed from pixels)
  run_all.sh                  all checks at once
  fetch_data.sh               downloads the binary outputs from Hugging Face into a GitHub checkout
workflows/<suite>/<group>/<job>.json
                              the API workflow of each of the 2482 jobs, exactly what was sent to ComfyUI
                              (opens in ComfyUI: drag the file into the window)
workflows/INDEX.tsv           one line per job: pack, SHA, environment, flags, env vars, status, time, paths
harness/                      the harness code that ran and analysed everything
  config.json                 packs (repository + SHA), environments, ComfyUI versions — paths of the test machine
  workflows.py                workflow builders that follow the official templates
  make_suites.py, suites/     suite generator and the suites themselves (41)
  run_suite.py                runner: one server per group, page-cache eviction, HTTP API, monitoring
  helper_nodes/               helper nodes of the bench (conditioning and latents to and from files)
  metrics.py, condload.py     metrics and loading of saved conditioning
  analyze.py, analyze_hdd.py, analyze2.py, microbench_dequant.py
  chain*.sh, run_all.sh       the order in which the suites were actually run
data/
  runs/<suite>/<group>/group.json                 environment, pack, flags of the group
  runs/<suite>/<group>/server.log, monitor.csv    full ComfyUI log and monitoring every 250 ms
  runs/<suite>/<group>/<job>/job.json             API workflow + parameters + pack and ComfyUI SHA + flags + env
  runs/<suite>/<group>/<job>/result.json          status, error, time of every step, memory peaks, sha256 of outputs
  runs/<suite>/<group>/outputs/<job>/             PNG, .latent (as ComfyUI saved them)
  runs/<suite>/_run_suite.py, _workflows.py       snapshot of the harness code when the suite was run
  runs/<suite>/_old_*, runs_archive/              runs hit by test bench errors (see ISSUES.md), excluded from the analysis
  runs/metadata.jsonl                             one row per PNG for the Hugging Face Dataset Viewer
  condcache/                  text-encoder conditioning per pack (.pt), MiniMax latents
  reports/                    analysis tables: jobs.csv, compare_*.csv, hdd.md|json, s16_20.md|json, s20d_enc.json,
                              microbench/, pytest_next_E*.xml
  pytest_next/                Next pytest runs (E1, E2, E1 + patch 0001)
  videos/                     MP4 with audio (LTX-2.5, MiniMax H3, Wan, HunyuanVideo 1.5)
  envs/                       pip freeze and versions of each environment
  manifests/                  sha256 and sources of the first-round models
```

There are no model files in the package: that would be about 400 GB of third-party weights. Instead, [MODELS.md](MODELS.md) and `models.tsv` give the source and sha256 of every file.

Logs and `job.json` contain absolute paths of the test machine (`/mnt/nvme-data/gguf-bench/…`, `/home/<user>/gguf-bench-venvs/…`). They are kept as they are, because they are the record of the run.

## Level 1. Data integrity

```bash
python3 verify/verify_outputs.py              # seconds
python3 verify/verify_outputs.py --checksums  # plus sha256 of all ~6 GB of the package
```

**What is checked.**
- `run_suite.py` writes the sha256 of every output file into `result.json` right after the job finishes. The script recomputes the sha256 of all 4674 outputs and compares them with that record. This shows that no image and no latent was replaced after the run.
- Every file in `workflows/` equals the API workflow in `job.json`.

Expected output:

```
result.json checked: 2478; output files checked: 4674; workflows checked: 2482
OK
```

## Level 2. The main claim: Next == city96

```bash
pip install pillow
python3 verify/verify_claims.py           # summary per suite, ~25 s
python3 verify/verify_claims.py --list    # every pair with its verdict
```

The script uses neither the report nor the bench's analysis code:
- it takes a Next group and a city96 group with the same suffix in one suite (`next__r1` ↔ `city96__r1`, `next_h` ↔ `city96_h`, …) and the same job;
- it compares PNGs by pixels (PNG metadata is ignored: it holds the embedded workflow with the pack's node names);
- it compares `.latent` files by the raw bytes of every tensor, with its own safetensors parser.

Expected result:

```
== Round 1 (suites 01-11): Next vs city96
TOTAL                           268    286    268 / 269
== Round 2 (suites 16-20): Next vs city96
TOTAL                            91    110     91 / 91
```

All 18 differences of the first round but one are IQ1/IQ2/IQ3. The exception is Z-Image Q8_0 Z4, which did not reproduce ([ISSUES N6](ISSUES.md#n6-a-single-non-reproducible-mismatch)). All 19 differences of the second round are IQ1/IQ2/IQ3 ([why](RESULTS.md#12-why-iq1iq2iq3-differ)). The script prints the name of every differing job.

`verify_forks.py` checks the same way the identity claims about the forks, the determinism of Nif00 and NewBie, HDD == NVMe and the output of patch 0001 (41 claims).

## Level 3. The numbers in the report

```bash
python3 verify/verify_numbers.py    # the README "Key numbers" table
python3 verify/verify_tables.py     # every cell of the speed, memory and microbenchmark tables of RESULTS (541 checks)
python3 verify/verify_quality.py    # PSNR against bf16 from pixels, SSIM/LPIPS from the analysis tables (97 checks)
bash verify/run_all.sh              # all checks at once
```

- `verify_numbers.py` recomputes from `result.json` every number of the [README](README.md#key-numbers) "Key numbers" table and prints it next to the printed value with ✓/✗.
- `verify_tables.py` and `verify_quality.py` do the same for the tables of [RESULTS.md](RESULTS.md). Every check carries its section number. The verdict `ok` means the value equals the printed one after rounding to the same precision.
- Definitions (warm step, full time, sampling, GiB): [methodology](METHODOLOGY.md#metrics).

All the other tables of [RESULTS.md](RESULTS.md) were built by the analysis scripts in `harness/`; they can be rebuilt from the package data into a separate folder and compared with the ones in `data/reports/`:

```bash
# needs a venv with pandas, numpy, torch (CPU is enough), lpips, scikit-image, pillow, safetensors
cd harness
export GGUF_BENCH_ROOT=$PWD/../data GGUF_BENCH_REPORTS=/tmp/regen LPIPS_DEVICE=cpu
python analyze_hdd.py                          # -> /tmp/regen/hdd.md|json      (seconds)
python analyze2.py                             # -> /tmp/regen/s16_20.md|json   (LPIPS on CPU, tens of minutes)
python analyze.py collect                      # -> /tmp/regen/jobs.csv
python analyze.py compare 01_anima_quality     # -> /tmp/regen/compare_01_anima_quality.csv, and so on for each suite
diff /tmp/regen/hdd.md ../data/reports/hdd.md
```

Checked when the package was built on 2026-11-28:
- `hdd.md` rebuilds from the package byte for byte;
- `jobs.csv` matches the original in all 1776 first-round rows to the last digit (status, full time, sampling, steps); the package holds the full version for all 2482 jobs;
- `s16_20.md|json` were rebuilt from the package and match the previous ones. The only new part is the 20d text-encoder comparison, which the earlier version of `analyze2.py` lost because of a bug ([ISSUES, test bench error 7](ISSUES.md#test-bench-errors-and-how-they-were-fixed)).

The copies of the analysis scripts in the package differ in one thing only: where they read the data and write the tables (`GGUF_BENCH_ROOT`, `GGUF_BENCH_REPORTS`, lines marked `# package:`). By default they behave as on the test machine.

## Level 4. Rerun a job

This needs a GPU, the models from [MODELS.md](MODELS.md) (check them by sha256), clones of the packs at the commits from the [methodology](METHODOLOGY.md#packs-what-was-compared) and ComfyUI `63be2f9b` (v0.42.1).

1. Fix the paths in `harness/config.json`: `bench_root`, `models_root`, `comfy_src`, the `venv` of each environment. Library versions for the venvs are in `data/envs/*.freeze.txt`.
2. Put the pack clones into `<bench_root>/src/<src from config.json>`.
3. Run a suite or part of it:

```bash
cd harness
python run_suite.py suites/02_anima_speed.json                                    # whole suite; jobs with a result.json are skipped
python run_suite.py suites/02_anima_speed.json --only-groups city96__r0 next__r0 --force
python run_suite.py suites/16a_models.json --only-jobs qwen_image_p1_s42 --force
```

`run_suite.py` creates a ComfyUI folder per (environment, pack) pair with that single pack in `custom_nodes`, evicts the models from the page cache, starts the server and submits the workflows. The groups of suite 17c start their server inside a cgroup themselves: the group sets `cmd_prefix` = `systemd-run --user --scope -p MemoryMax=8G [-p MemorySwapMax=0]`.

You can also skip the harness: open a file from `workflows/` in your own ComfyUI with the same pack and the same models. The seed is fixed in the workflow. With the same torch and ComfyUI versions, the Next and city96 image should be bit-for-bit equal to `data/runs/…/outputs/`. With other versions it changes in the same way for both packs ([why](RESULTS.md#noise-floor)).

## How to find the data behind any line of the report

1. The heading of each RESULTS section names the suite, e.g. "(suite 17b)". [SUITES.md](SUITES.md) says what it ran.
2. `workflows/INDEX.tsv` lists all jobs of the suite: group (pack + variant), status, full time, path to the workflow and to `result.json`.
3. `data/runs/<suite>/<group>/<job>/result.json` — the time of every step (`sampler.steps_s`), memory peaks (`mem`), the error with its traceback if the job failed.
4. `data/runs/<suite>/<group>/outputs/<job>/` — the image or latent itself; `server.log` — what ComfyUI printed (including Next's lines about the mmap policy).

Example: "six model switches: city96 707 s, Next 495 s" is the sum of `wall_s` of the six `result.json` files in `data/runs/17b_switch/city96/` and `data/runs/17b_switch/next/`.

## Compare a new fork

1. Add the pack to `harness/config.json`: `src` (clone folder), `sha`, `dirname`, `repo`; if the node names differ, `node_map`.
2. Add the pack id to the groups of the suites you want in `make_suites.py` and regenerate `suites/`.
3. `python run_suite.py suites/<suite>.json --only-groups <new pack>…`. The jobs, seeds and order are the same, so the result is directly comparable with the package data, including with `verify/verify_claims.py`.

## Test the fixes on your own Next install

```bash
cd ComfyUI/custom_nodes/ComfyUI-GGUF-Next
git checkout -b bench-fixes 29360ec
git am /path/to/patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch
git am /path/to/patches/0002-tekken-default_num_special_tokens.patch
```

- **0001:** put a GGUF model larger than free RAM on an HDD or a USB disk. The log must not contain `keeping it memory-mapped`, and a step must run at the same speed as from NVMe.
- **0002:** the workflow `workflows/20f_tekken_fix/next_tk__ernie_turbo/ernie_turbo_p1_s42.json`, or the `image_ernie_image_turbo` template with `Ministral-3-3B-Base-2512.Q8_0.gguf` in `CLIPLoader (GGUF)`.
- **Ideogram 4 and Qwen-Image 2.1 on 4 GB:** start ComfyUI with `--reserve-vram 1` (workflows in `workflows/20f_tekken_fix/next_rv__*`).
