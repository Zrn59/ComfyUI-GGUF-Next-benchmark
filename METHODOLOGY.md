# Methodology

**English** · [Русский](ru/METHODOLOGY.md)

[← Back to contents](README.md)

- [Test bench](#test-bench)
- [Python environments](#python-environments)
- [ComfyUI versions](#comfyui-versions)
- [Packs (what was compared)](#packs-what-was-compared)
- [How the tests were run](#how-the-tests-were-run)
- [Special methods](#special-methods)
- [Metrics](#metrics)
- [How to read the tables](#how-to-read-the-tables)
- [Limitations and test bench errors](#limitations-and-test-bench-errors)

---

## Test bench

One machine, a mid-range laptop. This is deliberate: Next claims its gains precisely on low VRAM and RAM.

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop, **4 GB** VRAM (3790 MiB available), Ampere sm_86 |
| Driver / CUDA | 620.70.06 / CUDA 13.2 (torch cu132), cuDNN 9.20 |
| CPU | Intel Core i5-11400H, 6 cores / 12 threads |
| RAM | **15 GB**, about 9.5 GB free when idle |
| Swap | on NVMe |
| Model disk | NVMe Samsung PM991a (PCIe 3.0 ×4), btrfs |
| Slow disk (suites 15, 17d/e, 20b) | 2.5″ HDD Samsung Spinpoint M8 HN-M750MBB, 5400 rpm, ext4, about 91 MB/s sequential read (`dd iflag=direct`) |
| OS | TUXEDO OS (Ubuntu-based), Linux kernel 7.3.4, glibc 2.43 |

## Python environments

Each environment is a separate venv. The full `pip freeze` of each is in `data/envs/*.freeze.txt`, the key versions in `data/envs/*.json`.

| id | Python | torch | gguf | numpy | transformers | triton | comfy-aimdo | Purpose |
|---|---|---|---|---|---|---|---|---|
| **E1** | 3.12.8 | 2.12.1+cu132 | 0.19.0 | 2.5.4 | 5.24.1 | 3.7.1 | 0.5.6 | main; versions match the working environment of the Next author |
| E1chris | = E1 | | | | | | | E1 + ChrisColeTech dependencies (without qwen-tts, see [ISSUES](ISSUES.md#environment-problems)) |
| E2 | 3.12.8 | 2.9.1+cu128 | 0.13.0 | 1.26.4 | 4.57.3 | 3.5.1 | | older libraries and the oldest `gguf` that Next supports |
| E3 | 3.12.8 | 2.12.1+cu132 | 0.19.0 | 2.5.5 | 5.24.1 | 3.7.1 | 0.6.0 | ComfyUI 0.46.0 |
| A-analysis | | | | | | | | analysis only: lpips, scikit-image; not used for generation |

For suite 16c (`gguf` versions), `gguf` 0.17.1 and master (llama.cpp `ed2153e`, 2026-11-26) were swapped in through `PYTHONPATH` on top of E1: `gguf-bench-venvs/gguf-overlays/`.

xformers, SageAttention and flash-attn are not installed in any environment: attention is the stock PyTorch SDPA everywhere.

## ComfyUI versions

| Version | Commit | Used in |
|---|---|---|
| **v0.42.1** | `63be2f9b82ad0dac88a7ceaa28a9cf3154125a18` (2026-10-18) | every suite except 10; the version from the working environment of the Next author |
| v0.46.0 | `a277b5bf213e8a44fa34817b7770b54f86ef4cea` (2026-11-18) | suite 10, a check on the latest release |

The workflow templates come from the `comfyui_workflow_templates` 0.11.89 package.

## Packs (what was compared)

Each pack is pinned to a commit. Every (environment, pack) pair gets its own ComfyUI folder (`instances/<env>__<pack>/`) whose `custom_nodes` contains **only that pack**. It is a `git clone --shared` at the right SHA, so switching branches in the source clone does not affect running jobs.

| id in the tables | Repository | Branch | Commit |
|---|---|---|---|
| **next** | [Zrn59/ComfyUI-GGUF-Next](https://github.com/Zrn59/ComfyUI-GGUF-Next) | main | **`29360ec14789022466fae4bfa8af261315d59c66`** |
| city96 | [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | main | `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` |
| leejet | [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF) | main | `ff8d48666758866bcc9e93b22e1e07cb636e084f` |
| molbal | [molbal/ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF) | main | `3ae2b682c5fdb77609171ceb66cc93f18b976ba1` |
| nif00 | [Nif00/ComfyUI-GGUF](https://github.com/Nif00/ComfyUI-GGUF) | main | `b6a9358c40e0f36febd6b1b06ec3d1cd0fa82ce7` |
| rebel | [RealRebelAI/ComfyUI-GGUF-Rebel](https://github.com/RealRebelAI/ComfyUI-GGUF-Rebel) | main | `3b4c20dcfed26d2bdce3cef62c09e92221c47973` |
| vantage | [vantagewithai/Vantage-GGUF](https://github.com/vantagewithai/Vantage-GGUF) | main | `e9963a6f72d373d64679ed3a331f1feef69cb643` |
| calcuis | [calcuis/gguf](https://github.com/calcuis/gguf) | main | `98e433ad74cf96aa3aa8539a9c27f8f99cadd4cd` |
| chriscole | [ChrisColeTech/ComfyUI-GGUF-Loader](https://github.com/ChrisColeTech/ComfyUI-GGUF-Loader) | main | `109a281b1a49570cb708f8543efea6383baba40a` |
| laksjdjf_triton | [laksjdjf/ComfyUI-GGUF-triton](https://github.com/laksjdjf/ComfyUI-GGUF-triton) | dev | `d955d643bb0dfa07cc0f44b19db8ce868c31c8f5` |
| blepping_opt | [blepping/ComfyUI-GGUF](https://github.com/blepping/ComfyUI-GGUF) | feat_optimized_dequant | `33b2cd708695fc70f77b1be80393df2141d2f0fc` |
| stock | no GGUF pack: the stock ComfyUI loaders, bf16/fp16 reference | — | — |

**Variants built for the test** (not published; they live in the bench's clone):

| id | What it is | Commit |
|---|---|---|
| next_relmmap | Next with `GGUF_RELEASE_MMAP=1`: always copy the weights into RAM, as city96 does. The control for the mmap policy | `29360ec` |
| **next_fs** | Next + the slow-disk fix (`comfy.storage.fast_storage`), branch `bench-fast-storage`, [patch](patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch) | `46811d687d89f222c3ed76456ad622ea711554a6` |
| **next_tk** | Next + the Ministral-3 tokenizer fix, branch `bench-tekken-fix`, [patch](patches/0002-tekken-default_num_special_tokens.patch) | `c654aa5d58d7e200ab488ff53ffc0289449decc5` |
| next_rv, city96_rv | Next / city96 with the ComfyUI flag `--reserve-vram 1` | same as next / city96 |
| molbal_nokq | molbal with `COMFYUI_GGUF_KQUANT_BACKEND=none`, i.e. without its Triton backend | same as molbal |
| blepping_fix | blepping `feat_optimized_dequant` + a 1-line fix (`bias = None`) without which the branch crashes | `8b5182df43eb7ab29a4e4007f53f14abb33f599c` |
| blepping_tri | blepping_fix with `optimize=triton` | `8b5182d` |

### The tested version of Next

| | |
|---|---|
| Commit | `29360ec14789022466fae4bfa8af261315d59c66`, 2026-11-25, "Exact dequant reference check; README and docs claim only what is tested" |
| Package version | `0.1.0` (`pyproject.toml`) |
| Relation to the release | tag `v0.1.0` = `60857a5`; the test ran `v0.1.0` + 1 commit |
| Relation to `main` | on 2026-11-28 `origin/main` points to this same commit, so the current version was tested |
| Base | fork of city96 `6ea2651`: the same city96 commit it is compared with |

## How the tests were run

The goal is to run things the way a user does: a regular `python main.py`, the regular nodes, regular workflows.

1. **Workflows** are built from the official ComfyUI templates (`harness/workflows.py`): sampler settings, resolution, prompts and seeds come from the template. Only the loaders are swapped for the pack's GGUF nodes: `Unet Loader (GGUF)`, `CLIPLoader (GGUF)`, `DualCLIPLoader (GGUF)`, `TripleCLIPLoaderGGUF`, `QuadrupleCLIPLoaderGGUF`, and in some tests `Unet Loader (GGUF/Advanced)`. calcuis uses different node names; they are remapped automatically (`node_map` in `harness/config.json`).
2. A **suite** is a JSON file in `harness/suites/` with jobs and groups, generated by `harness/make_suites.py`. A **group** is one environment, one pack, one set of flags and environment variables.
3. **One group = one ComfyUI server** (`harness/run_suite.py`):
   - before the start, the group's model files are evicted from the page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`), so the first job of a group is a true cold start for every pack;
   - the server starts on `127.0.0.1` with its own `extra_model_paths.yaml`; all models come from one shared folder;
   - jobs are submitted through the HTTP API (`POST /prompt`, the same as the Queue button), progress is read from the websocket;
   - the first job of a group counts as cold, the others as warm;
   - after the group the server is stopped.
4. **Order.** In speed suites the packs alternate by round (ABAB…), to spread out drift in temperature and memory state. Speed suites ran only after all downloads had finished, with no background load, strictly one at a time.
5. **Monitoring** every 250 ms over the whole group: VRAM (`nvidia-smi`), RssAnon/RssFile/VmSwap of the ComfyUI process, system swap-in/out and major faults, `MemAvailable`.
6. **What is saved** for each job (`data/runs/<suite>/<group>/<job>/`):
   - `job.json`: the final API workflow, all parameters, pack and ComfyUI SHA, flags, environment variables;
   - `result.json`: status, full time, time of every step, memory peaks, paths and sha256 of the output files;
   - outputs (PNG, `.latent`, video) in `data/runs/<suite>/<group>/outputs/`, the server log in `server.log`, the time series in `monitor.csv`.
7. **Analysis** runs separately, in the A-analysis venv (`harness/analyze.py`, `analyze_hdd.py`, `analyze2.py`). The result is `data/reports/*.csv|md|json`.

## Special methods

**Shared conditioning for the large video models** (LTX-2.5, MiniMax H3, suites 07, 12, 16d). The Gemma 4 12B and Qwen3-VL-32B text encoders do not load in every pack. To compare the diffusion model itself, the encoder is first run in each pack separately and the conditioning is saved to `data/condcache/` (the tensors are compared). Then every pack samples from **the same** conditioning, encoded by Next, and the same empty latent. The bench has helper nodes for this in `harness/helper_nodes/` (saving and loading conditioning and latents, an empty MiniMax latent). Groups with these nodes carry the suffix `_h`.

**Synthetic quants.** There are no ready-made IQ and TQ files for diffusion models: city96's `lcpp.patch` (and Next's copy of it) forbids IQ for image models. So for Anima turbo v1.1 they were built by hand: city96's `tools/convert.py` + llama.cpp b3962 with the city96 patch, with the ban removed.
- IQ4_XS, IQ4_NL, IQ3_M (=IQ3_S), IQ3_XXS — without an imatrix.
- IQ2_XS, IQ2_XXS, IQ1_S, TQ1_0, TQ2_0 — with a uniform imatrix. All layers are quantized, so their images are noise. They test only the speed and the identity of dequantization between packs.
- Such files are marked "synth." in the tables.

**Too little RAM** (suite 17c). The memory limit is set with a cgroup: `systemd-run --user --scope -p MemoryMax=8G`, and the no-swap variant adds `-p MemorySwapMax=0`.

**Slow disk** (suites 15a/b/c, 17d/e). Only the diffusion models are copied to the HDD (`models/diffusion_models/hdd/`); text encoders and VAEs stay on NVMe. The control is the same suite with the path without `hdd/` (15c) or the earlier NVMe runs (07b/07c/12c).

**`gguf` versions** (suite 16c). The package is swapped through `PYTHONPATH` in the same city96 and Next groups.

## Metrics

**Identity**
- **Bitwise (`==`, "bit for bit")** — the PNG pixels are fully equal and, if there is a latent (`SaveLatent`), it is equal too, by `torch.equal`. PNG metadata (the embedded workflow) is ignored.
- For video and audio the latents are compared; for text encoders, the conditioning tensors.

**Distance between images** (only when not bitwise equal)
- **PSNR**, dB — over RGB 0..255. Higher is closer; ∞ means bitwise equal.
- **SSIM** — mean over channels, Gaussian window 11/1.5. 1.0 means equal.
- **LPIPS** (AlexNet) — perceptual distance. 0 means equal.
- **rel L2** — for latents and conditioning: ‖a − b‖ / ‖b‖.

**Speed**
- **Full job time (wall)** — from queueing to the finished result, including model loading, encoding, sampling and decoding.
- **Sampling** — from the first to the last sampler step.
- **Step time** — from the websocket `progress` messages, stored in `result.json` → `sampler.steps_s`.
- **Warm speed, s/step** — one rule for every suite: **the mean of the steps without the first one** (`sampler.steady_mean_s`), i.e. the time of the warm part of sampling divided by the number of warm steps. The first step is excluded because it includes loading the weights onto the GPU. If a cell covers several jobs or rounds, the median of those values is taken. In the IQ quant table ([RESULTS §3.4](RESULTS.md#34-iq-quants-in-full-generation-anima-10241024-sstep)) it is the job with prompt A1.
  - Why the mean and not the median of the steps: some packs report progress unevenly (Nif00's Z-Image steps come in as 4.08, 2.04, 4.53, 4.53 s), and the median overstates the time (4.53 instead of the real 4.12 s/step). The mean equals the real throughput.
  - If a job has few steps and one of the warm steps is slow (paging the weights in from mmap), the mean shows it honestly: Next on HunyuanVideo 1.5 with 4 steps gets 46.9 s/step against a steady 36.6 s. Such cases are explained in the text next to the table.

  Every number of the speed and memory tables is recomputed from `result.json` by `verify/verify_numbers.py` and `verify/verify_tables.py` with this rule.

**Memory**
All memory amounts in the report are in GiB (2³⁰ bytes), although written as "GB"; model file sizes are in GB (10⁹ bytes).
- **VRAM, peak** — from `nvidia-smi`, MiB.
- **Regular RAM (RssAnon)** — anonymous memory of the process: copied weights, tensors. This is what the mmap policy saves.
- **RssFile** — pages of the model files in the page cache mapped into the process. The kernel can drop them without swapping.
- **swap-in** — the number of 4 KiB pages read back from swap during the job. A good indicator of "the model did not fit in RAM".

## How to read the tables

### Symbols

| Symbol | Meaning |
|---|---|
| ✅ | works or confirmed |
| ❌ | does not work (the error text is next to it) or the claim did not hold |
| ⚠️ | works with a caveat or partly confirmed |
| `==` | bitwise equal to the reference of the column or row |
| `≠` | differs; the number next to it is PSNR in dB or rel L2 |
| **bold** | Next, or the key number of the row |
| "synth." | synthetic quant, see [above](#special-methods) |
| — | no data: the pack does not load the model, or it was not measured |

### What the numbers mean

| What you see | What it means |
|---|---|
| "bit for bit", `==`, "N / N identical" | The result is indistinguishable from the reference; quality does not change at all. This is the main criterion of interchangeability with city96 |
| PSNR > 40 dB | Rounding-level difference, invisible to the eye |
| PSNR 25–40 dB, LPIPS < 0.1 | The same image and composition, small differences in details |
| PSNR 15–25 dB | Visibly different details, same composition |
| PSNR < 15 dB | A different image (on 4–8-step models even a torch version change does this, see [RESULTS §2](RESULTS.md#noise-floor)) |
| rel L2 ≈ 1e-6…1e-4 | Practically the same conditioning, a different order of operations |
| rel L2 ≥ 1e-3 | A different computation path; the image will differ |
| "s/step" | Warm speed: mean of the steps without the first; over several jobs, the median (see [above](#metrics)) |
| "A / B" in a time cell | Cold / warm run, or round 1 / round 2; the table header says which |
| "+11%" | Next's step is 11% faster than city96's |
| "N×" | city96's time divided by Next's time |

**A comparison with city96 is valid only within one environment.** Changing torch 2.9 → 2.12 alone changes the image of an 8-step model about as much as quantizing to Q8_0. That is why packs are always compared with the same environment, ComfyUI version and flags.

### Group and job names

These names appear in `data/reports/*.md`, `data/runs/` and in the tables.

| Pattern | Example | Meaning |
|---|---|---|
| `<pack>__r<N>` | `city96__r1` | pack, round N (ABAB alternation) |
| `<pack>__<model>` | `next__hidream_fast` | pack and model, one server per model |
| `<pack>_h` | `next_relmmap_h` | group with the bench's helper nodes (shared conditioning) |
| `<model>_<quant>_<prompt>_s<seed>_<size>` | `anima_Q4_K_M_A1_s42_1024x1024` | job: quant, prompt (A1 = Anima prompt 1; Z — Z-Image, F — Flux, W — Wan), seed, resolution |
| `…__rep<N>` | `flux_Q4_K_S_F1_s42_1024__rep2` | repeat of the same job in the same server (determinism) |
| `_old_…`, `data/runs_archive/` | | runs hit by a test bench error, kept for transparency and excluded from the analysis |

## Limitations and test bench errors

**Coverage**
- **One machine:** a laptop RTX 3050 4 GB with 15 GB RAM. On cards with more VRAM and RAM, Next's mmap gain will not show, and the share of dequantization in a step will be different.
- **Not tested:** Windows, AMD/ROCm, cards with more VRAM, SATA SSD (no such hardware); swap on a slow disk (needs `sudo`).
- **Mistral Small 3.x 24B** (the FLUX.2 dev text encoder) does not fit. Bug [N1](ISSUES.md#n1-ministral-3--mistral-3-keyerror-default_num_special_tokens) most likely affects it too.
- **Quant substitutions:** Wan 2.2 14B, Qwen-Image and HiDream were tested as Q3_K_M instead of Q4_K_M, because the Q4_K_M files did not fit on the disk. Wan 14B ran 33 frames instead of the template's 81: 81 frames do not fit in 4 GB in any pack.
- **Prompt enhancers** of the templates were not used; prompts were fed as they are.

**Accuracy of the conclusions**
- **Synthetic IQ and TQ UNets** were built around city96's ban. IQ2/IQ1/TQ test only dequantization: their images are noise. The real IQ files are Unsloth UD text encoders, and those were tested too (Qwen3-4B UD-IQ1_S…IQ3_XXS).
- **Flux, Wan and Z-Image speed in the first round** — one run per job. Warm steps are stable (±0.5%), but the full time depends on the page cache. In the second round (suite 20a) speed was re-checked over 3 rounds and the conclusions held.
- **MiniMax H3:** packs were compared in a shortened mode (608×352, 22 frames, 8 steps, no LoRA). The full template with LoRA was run on Next, Next `RELEASE_MMAP=1` and molbal ([§6.2](RESULTS.md#62-full-minimax-h3-template-with-turbo-lora-suite-14), [§8.13](RESULTS.md#813-full-minimax-h3-template-in-other-packs-suite-18b)).
- **HDD:** one disk, 5400 rpm, with swap on NVMe. If swap is on a slow disk too, city96 will suffer as well. LTX and MiniMax on the HDD ran in one round, images in two.
- **NewBie** is nondeterministic by itself (the stock path), so packs are not compared on it.
- **PSNR against the original on few-step models** measures the model's sensitivity more than the "quality" of the quant: a torch version change gives a difference of the same order ([RESULTS §2](RESULTS.md#noise-floor)).

**Test bench errors.** Every error found was fixed and the jobs were rerun. The full list, with where the old data is: [ISSUES.md](ISSUES.md#test-bench-errors-and-how-they-were-fixed).
