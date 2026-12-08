# ComfyUI-GGUF-Next: an independent, reproducible benchmark

**English** · [Русский](ru/README.md)

> **Note:** This repository contains benchmark results for **v0.1.0** (Nov 2026). The `bench/` folder was added from the v0.2 development branch (`next-0.2`); full v0.2 benchmarking is in progress.

A test of [ComfyUI-GGUF-Next](https://github.com/Zrn59/ComfyUI-GGUF-Next) against [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) and nine forks and alternative packs. Models were run the way a user runs them: official ComfyUI templates, a clean ComfyUI per pack, the regular nodes, the HTTP API.

| | |
|---|---|
| **Next version** | `main@29360ec` (2026-11-25) = release `v0.1.0` + 1 commit, package `0.1.0`; as of 2026-11-28 this is the current `main` |
| **Compared with** | city96 `6ea2651` (the base of the Next fork), leejet, molbal, Nif00, RealRebelAI, Vantage, calcuis, ChrisColeTech, blepping, laksjdjf — [commits](METHODOLOGY.md#packs-what-was-compared) |
| **ComfyUI** | v0.42.1 (main), v0.46.0 (check) |
| **Environments** | torch 2.12.1 + gguf 0.19.0 (main); torch 2.9.1 + gguf 0.13.0; gguf 0.17.1 and master |
| **Hardware** | RTX 3050 Laptop **4 GB**, **15 GB RAM**, NVMe + 5400 rpm HDD, Linux |
| **Scope** | 41 suites, **2481 jobs** (2163 successful), 38.7 GPU hours, **119 model files**: 22 diffusion models, 10 GGUF text-encoder families |
| **Dates** | 25–28 November 2026 |

## Where the data is

| Where | What | Size |
|---|---|---|
| **GitHub** — [Zrn59/ComfyUI-GGUF-Next-benchmark](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark) | report, harness code, verification scripts, patches, workflows of every job, `job.json` / `result.json`, ComfyUI logs, monitoring, analysis tables | 0.17 GB |
| **Hugging Face** — [datasets/Zrn59/ComfyUI-GGUF-Next-benchmark](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark) | **the full package**: all of the above plus the binary outputs — 2593 PNGs, 2062 latents, text-encoder conditioning, videos. The images can be browsed in the Dataset Viewer and filtered by pack, model, quant and identity with city96 | 6.7 GB |

The paths are the same in both places. If you cloned GitHub, `bash verify/fetch_data.sh` downloads the binary files from Hugging Face into `data/`. After that the clone equals the full package and every check works.

## Don't take our word for it — verify

The package holds everything the report is built on:
- the workflow of each of the 2482 jobs (`workflows/`);
- every output: 2593 PNGs, 2062 latents, videos (`data/runs/…/outputs/`);
- the time of every sampler step and the memory peaks (`result.json`), full ComfyUI logs;
- the harness code (`harness/`) and the analysis tables (`data/reports/`).

Six scripts recompute the report straight from the raw data, with no GPU and no models. They need only Python, numpy and Pillow, and take about 1.5 minutes in total:

```bash
bash verify/run_all.sh
```

| Script | What it checks | Result |
|---|---|---|
| `verify_outputs.py` | 4674 outputs against the sha256 recorded when each job finished; 2482 workflows against `job.json` | OK |
| `verify_claims.py` | Next against city96, by pixels and tensors | 268/269 and 91/91 |
| `verify_numbers.py` | every number of the "Key numbers" table below | all agree |
| `verify_tables.py` | every cell of the speed, memory and microbenchmark tables in RESULTS | 541 of 541 |
| `verify_quality.py` | PSNR against bf16, recomputed from pixels; SSIM/LPIPS from the analysis tables | 97 of 97 |
| `verify_forks.py` | identity of the forks, determinism of Nif00 and NewBie, HDD == NVMe, patch 0001 | 41 of 41 |

How to find the data behind any line of the report, rebuild the analysis tables and rerun any job on your own machine: [REPRODUCE.md](REPRODUCE.md).

## Summary

1. **Quality — the same as city96, bit for bit.** On all regular quants (Q2_K…Q8_0, K-quants, TQ) Next produces the same image and the same latent as city96: 268/269 pairs in the first round and 91/91 in the second. These numbers are recomputed from the raw outputs by [`verify/verify_claims.py`](verify/verify_claims.py). The identity holds on two versions of torch and of ComfyUI, with every launch flag, with LoRA, on CPU and with too little RAM. Old workflows give the same images.
   - The exception is IQ1/IQ2/IQ3: a difference in the last bit, PSNR 20–40 dB against city96 ([why](RESULTS.md#12-why-iq1iq2iq3-differ)).
2. **Speed.** When the model fits in RAM, Next is level with city96 or 3–11% faster. It wins big in three cases:
   - IQ and TQ quants: 6.5–24×, dequantization on the GPU instead of numpy;
   - models larger than free RAM: 2–3.7×, mmap instead of copying into swap;
   - switching models in one server: −30%.
3. **Compatibility — the best of all packs.** Of 16 new models run from official templates, only Next ran all of them: three need `--reserve-vram 1`, ERNIE needs a fix from this test. city96 and leejet failed on 7 models, Nif00 on 4, molbal on 3. Next loads Gemma 4, Gemma 2, Qwen3-VL, MiniMax H3 and sd.cpp files.
4. **4 problems found in Next.** Two are fixed and verified by patches from this test (not merged into the repository). Details below and in [ISSUES.md](ISSUES.md).

## Key numbers

| Scenario | city96 | **Next** | Difference |
|---|---|---|---|
| Anima Q4_K_M 512², s/step | 0.683 | **0.617** | +11% |
| Anima Q4_K_M 1024², s/step | 1.750 | **1.691** | +3.5% |
| Anima / Z-Image / Flux / Wan, model fits in RAM | | | level (±1%) |
| IQ3_XXS UNet (synth.), s/step | 49.7 | **2.03** | 24× |
| TQ1_0 / TQ2_0 (synth.), s/step | 13.8 / 10.4–11.1 | **1.88 / 1.59** | 6.5–7.3× |
| Qwen3-4B UD-IQ1_S text encoder, s | 43.8 | **10.8** | 4× |
| LTX-2.5 22B (15.7 GB > RAM), 8-step sampling | 435–482 s | **129–229 s** | 2–3.7× |
| LTX-2.5 in full, two stages, 1280×704×97 | 960 s | **339 s** | 2.8× |
| FLUX schnell Q8_0, 3 rounds | 101 ± 18 s | **71 ± 1.5 s** | −30% |
| Six model switches in one server | 707 s | **495 s** | −30% |
| Wan 2.2 14B (two models of 7.2 GB) | 299 s | **257 s** | −14% |
| **8 GB RAM without swap**, Flux Q8_0 | ❌ OOM killer | **✅ 65 s** | only Next works |
| 8 GB RAM with swap, Flux Q8_0 | 609 s | **303 s** | 2× |
| Qwen-Image 20B Q3_K_M, 1328² | **193 s** | 225 s | −16%: a step from mmap is slower |
| HunyuanVideo 1.5 480p, 4 steps | **310 s** | 380 s | −23%: the second step pages the model in from mmap |
| HDD, Flux Q8_0, cold, round 1 / 2 | **294 / 304 s** | 598 / 597 s → **291 / 295 s** with the patch | issue N3, fixed |

All tables: [RESULTS.md](RESULTS.md).

## Problems found in Next

| # | Problem | Status |
|---|---|---|
| [N1](ISSUES.md#n1-ministral-3--mistral-3-keyerror-default_num_special_tokens) | The **Ministral-3 / Mistral 3** text encoder (ERNIE-Image) does not load on ComfyUI ≥ 0.42: `KeyError: 'default_num_special_tokens'` | ✅ [patch 0002](patches/0002-tekken-default_num_special_tokens.patch), 2 lines, verified |
| [N2](ISSUES.md#n2-cuda-oom-during-dequantization-on-4-gb-ideogram-4-qwen-image-21) | On 4 GB, **Ideogram 4 and Qwen-Image 2.1** fail with CUDA OOM during dequantization; molbal and Nif00 do not | ⚠️ worked around with `--reserve-vram 1`, verified |
| [N3](ISSUES.md#n3-the-mmap-policy-loses-on-a-slow-disk) | On an **HDD** the mmap policy makes Next 2–3× slower than city96 | ✅ [patch 0001](patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch) (`comfy.storage.fast_storage`), verified |
| [N4](ISSUES.md#n4-pytest-fails-on-gguf-master-on-ampere) | `test_compile_path` fails on `gguf` master on RTX 30xx (F8_E4M3) | open |

The Next README also has some inaccuracies ([CLAIMS.md](CLAIMS.md)):
- the LTX time is the whole sampling, not one step;
- "bit for bit" without a caveat for IQ1–IQ3;
- no caveat about slow disks;
- "only Next encodes Qwen3-VL-32B on 4 GB" did not hold.

## What was tested

| Area | What exactly | Where |
|---|---|---|
| Quality | Anima (turbo, base, LoRA), Z-Image, FLUX schnell/dev, Wan 2.2 5B, LTX-2.5; 7 Anima quants × 5 prompts × 2 seeds; 5 resolutions | [§1](RESULTS.md#1-quality-next-vs-city96), [§2](RESULTS.md#2-quant-quality-vs-the-original-same-for-city96-and-next) |
| New models | ERNIE-Image, NetaYume Lumina, NewBie, HiDream, SD3.5 Medium/Large, Chroma, FLUX dev, FLUX.2/FLUX.3 klein, Krea 2, Ideogram 4, Qwen-Image and 2.1, HunyuanVideo 1.5, Wan 2.2 14B, MiniMax H3 | [§8.1](RESULTS.md#81-new-models-from-official-templates-suite-16a), [§6.1](RESULTS.md#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d) |
| Text encoders | T5, UMT5, Qwen3 0.6B/4B (down to UD-IQ1_S), Qwen2.5-VL, Qwen3-VL 4B/8B/32B, Gemma 2/3/4, Llama 3.1, Ministral-3 | [§8.2](RESULTS.md#82-text-encoders-on-their-own-suite-20d) |
| Quants | Q8_0…Q2_K, K-quants, BF16-GGUF, IQ4_XS/NL, IQ3_M/XXS, IQ2_XS/XXS, IQ1_S, TQ1_0/TQ2_0 | [§3.4](RESULTS.md#34-iq-quants-in-full-generation-anima-10241024-sstep), [§8.5](RESULTS.md#85-ultra-low-quants-tq1_0-tq2_0-iq2_xs-iq2_xxs-iq1_s-suite-16b) |
| Environment | torch 2.12/2.9; gguf 0.13/0.17.1/0.19/master; ComfyUI 0.42.1/0.46.0; 6 sets of launch flags; CPU | [§1.1](RESULTS.md#11-bit-exact-match-per-suite), [§3.5](RESULTS.md#35-launch-flags-anima-q4_k_m-10241024-warm-sstep), [§8.7](RESULTS.md#87-gguf-versions-suite-16c-and-pytest), [§8.17](RESULTS.md#817-cpu-suite-20e) |
| Memory | models larger than RAM, 8 GB RAM with and without swap, model switching, HDD | [§3.3](RESULTS.md#33-ltx-25-22b-q4_k_m-157-gb-file-15-gb-ram-640352-97-frames-8-steps-of-stage-1), [§7](RESULTS.md#7-models-on-a-slow-disk-suites-15a15b15c), [§8.9](RESULTS.md#89-switching-models-in-one-server-suite-17b)–[§8.11](RESULTS.md#811-the-hdd-fix-checking-fast_storage-suites-17d17e) |
| Next options | Advanced: `dequant_dtype`, `patch_dtype`, `patch_on_device`; `compile_dequant`; `GGUF_RELEASE_MMAP` | [§4](RESULTS.md#4-compile_dequant-in-next), [§8.6](RESULTS.md#86-advanced-loader-options-patch_on_device-and-patch_dtype-suite-16b) |
| Kernels | dequantization microbenchmark of 14 types, accuracy against gguf-py; Next's pytest | [§5](RESULTS.md#5-dequantization-microbenchmark) |
| Full templates | MiniMax H3 864×480×124 with turbo LoRA, LTX-2.5 in two stages with audio | [§6.2](RESULTS.md#62-full-minimax-h3-template-with-turbo-lora-suite-14), [§8.18](RESULTS.md#818-ltx-25-in-full-two-stages-suite-16d) |

**Not tested:** Windows, AMD, cards with more VRAM, SATA SSD, swap on a slow disk, Mistral Small 24B. Details in the [limitations](METHODOLOGY.md#limitations-and-test-bench-errors).

## Documents

| File | Contents |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | test bench, environments, every pack with its commit, how the tests were run, metrics, **how to read the tables** (symbols, PSNR thresholds, group names), limitations |
| [MODELS.md](MODELS.md) | **the exact list** of every model file: name, quant, size, Hugging Face source, sha256, suites it was used in |
| [SUITES.md](SUITES.md) | catalogue of the 41 suites: what each tests, parameters, packs, number of jobs, links to the results |
| [RESULTS.md](RESULTS.md) | all results with tables |
| [ISSUES.md](ISSUES.md) | every problem found (Next, forks, environment), the fixes, **the test bench's own errors and how they were fixed** |
| [CLAIMS.md](CLAIMS.md) | every claim of the Next README: confirmed or not |
| [REPRODUCE.md](REPRODUCE.md) | **verification and reproduction**: package layout, 4 levels of checks, how to find the data behind a line of the report, how to rerun a job, add a fork, test the patches |
| [patches/](patches/) | two patches to Next, written and verified during the test |
| [verify/](verify/) | verification scripts: integrity, Next == city96, key numbers, tables, quality, forks |
| [workflows/](workflows/) | API workflows of all 2482 jobs + `INDEX.tsv` (pack, SHA, flags, status, time, paths) |
| [harness/](harness/) | harness code: workflow builders, suites, runner, analysis |
| `data/` | raw data: `runs/` (job.json, result.json, outputs, logs, monitoring), `reports/`, `condcache/`, `videos/`, `envs/`, `manifests/`, `pytest_next/` |
| [models.tsv](models.tsv), `CHECKSUMS.sha256` | sha256 of every model; sha256 of every file of the package |
| [ru/](ru/README.md) | the same documents in Russian |

## How to read this in one minute

- **"bit for bit", `==`** — the result is bitwise equal to the reference, so quality does not change. This is the main criterion.
- **PSNR** in dB: above 40 — a rounding-level difference; 25–40 — the same image and composition, small details differ; below 20 — a visibly different image.
- **s/step** — the time of a sampler step, excluding the first one ("warm" speed; the exact definition is in the methodology). **Full time** — the whole job, including model loading.
- **Cold start** — the model file has just been evicted from the page cache.
- ✅ works or confirmed · ❌ does not work or not confirmed · ⚠️ with a caveat · "synth." — a synthetic quant.

Details: [METHODOLOGY.md](METHODOLOGY.md#how-to-read-the-tables).

## Bottom line

Next is a drop-in replacement for city96: old workflows give the same images, except IQ1–IQ3 where the difference is at rounding level. It clearly pays off on IQ and TQ files, on models larger than RAM, when switching models, and on machines with little RAM. On models that fit in RAM, Next is simply level. Weak spots:
- an HDD (without patch 0001);
- 4 GB with the largest new models (`--reserve-vram 1`);
- the Mistral 3 text encoder (without patch 0002);
- models that Next kept in mmap when there are few steps: re-reading the weights does not pay off and the generation is slower than with city96 (Qwen-Image 20B, 8 steps; HunyuanVideo 1.5, 4 steps).
