# Problems found

**English** · [Русский](ru/ISSUES.md)

[← Back to contents](README.md)

Every problem found during the test, in Next, in the Next README, in the forks, in the environment and in the test bench itself. Each entry says what was fixed, verified or left open.

- [Summary](#summary)
- [Problems in Next](#problems-in-next)
- [Trade-offs of the mmap policy (not bugs)](#trade-offs-of-the-mmap-policy-not-bugs)
- [Fixes written and verified during the test](#fixes-written-and-verified-during-the-test)
- [Inaccuracies in the Next README](#inaccuracies-in-the-next-readme)
- [Problems of the forks](#problems-of-the-forks)
- [Problems of the environment and of ComfyUI itself](#environment-problems)
- [Test bench errors and how they were fixed](#test-bench-errors-and-how-they-were-fixed)

---

## Summary

| # | Where | Problem | Severity | Status |
|---|---|---|---|---|
| [N1](#n1-ministral-3--mistral-3-keyerror-default_num_special_tokens) | Next `loader.py` | The Ministral-3 text encoder (ERNIE-Image) does not load on ComfyUI ≥ 0.42: `KeyError: 'default_num_special_tokens'` | high: a listed model does not work | ✅ fixed in patch 0002 and verified; not merged into the repository |
| [N2](#n2-cuda-oom-during-dequantization-on-4-gb-ideogram-4-qwen-image-21) | Next + ComfyUI | CUDA OOM during weight dequantization on 4 GB (Ideogram 4, Qwen-Image 2.1), although molbal and Nif00 cope | medium | ⚠️ worked around with `--reserve-vram 1` (verified); no code fix |
| [N3](#n3-the-mmap-policy-loses-on-a-slow-disk) | Next `nodes.py` | On an HDD the mmap policy makes Next 2–3× slower than city96 | high for HDD, USB and SATA | ✅ fixed in patch 0001 and verified; not merged into the repository |
| [N4](#n4-pytest-fails-on-gguf-master-on-ampere) | Next tests | `test_compile_path` fails on `gguf` master on RTX 30xx (F8_E4M3 + Triton) | low: test only | open |
| [N5](#n5-iq1iq2iq3-are-not-bit-for-bit-with-city96) | Next, README | IQ1/IQ2/IQ3 give an image that differs from city96 at rounding level, while the README promises "bit for bit" | low: the README needs a caveat | open |
| [N6](#n6-a-single-non-reproducible-mismatch) | Next | One mismatch with city96 (Z-Image Q8_0 Z4) in ~500 generations; did not reproduce | unknown | does not reproduce |
| [O1](#o1-gguf-loaders-do-not-tell-comfyui-the-file-path) | all GGUF packs | The loaders do not call `comfy.storage.annotate_state_dict`: the core treats the disk as slow, `paths=[]` | observation | open |

Inaccuracies in the Next README are in a [separate section](#inaccuracies-in-the-next-readme) and in detail in [CLAIMS.md](CLAIMS.md).

---

## Problems in Next

### N1. Ministral-3 / Mistral 3: `KeyError: 'default_num_special_tokens'`

**Symptom.** `CLIPLoader (GGUF)` with `Ministral-3-3B-Base-2512.Q8_0.gguf` (type `flux2`, the ERNIE-Image text encoder) fails on ComfyUI 0.42.1:

```
File "comfy/text_encoders/bpe_tokenizer.py", in from_tekken_json
KeyError: 'default_num_special_tokens'
```

**Reproduction.** Suite 16a, group `next__ernie_turbo`; suite 20d, jobs `enc_ministral3_3b_Q8_0_*`.

**Cause.** `gguf_tekken_tokenizer_loader` in `loader.py` (code inherited from city96) builds the tekken JSON from the GGUF metadata without the field `config.default_num_special_tokens`. Since PR #15503 ("Don't depend on transformers for mistral and llama tokenizers", part of 0.42), ComfyUI parses tekken with its own parser, and this field became mandatory. city96's copy of the code never gets this far: the `mistral3` architecture is rejected earlier.

**Fix** — [patches/0002-tekken-default_num_special_tokens.patch](patches/0002-tekken-default_num_special_tokens.patch), 2 lines + a comment:

```python
    # comfy.text_encoders.bpe_tokenizer.from_tekken_json (ComfyUI #15503) needs this key; GGUF specials are ids 0..N-1
    data["config"]["default_num_special_tokens"] = len(data["special_tokens"])
```

The Ministral-3 GGUF holds exactly 1000 control tokens with ids 0…999, which matches Mistral's tekken format.

**Verification** (suite 20f, pack `next_tk`): the encoder encodes both prompts, ERNIE-Image Turbo generates normal images, 94 s cold start, 7.2 s/step.

**Not tested.** Mistral Small 3.x 24B (the FLUX.2 dev text encoder) goes through the same path and most likely fails the same way. 24B does not fit on this machine.

### N2. CUDA OOM during dequantization on 4 GB (Ideogram 4, Qwen-Image 2.1)

**Symptom.** On the first step, a CUDA OOM inside `dequantize_blocks_BF16` / `Q4_K` / `Q4_0`: a request of 192–936 MiB with 25–47 MiB free.

| Model | Next default | molbal | Nif00 | Next with `--reserve-vram 1` |
|---|---|---|---|---|
| Ideogram 4 Q4_0 (sd.cpp, cond + uncond) | ❌ OOM | ✅ | ✅ | ✅ 419 s, 19.15 s/step |
| Qwen-Image 2.1 Q4_0 (sd.cpp) | ❌ OOM | ❌ OOM | ❌ unknown arch | ✅ 176 s, 5.99 s/step |
| Qwen-Image 2.1 Turbo Q4_K_M | ⚠️ OOM on the cold run, the warm run passes | ⚠️ as Next | ✅ | ✅ 74 s, 6.12 s/step |

**Cause.** ComfyUI loads so many quantized weights into VRAM that there is no room left for the temporary fp16 tensor of the largest layer. Next dequantizes on the GPU, and the memory pools of molbal and Nif00 work differently.

**What was done.** `--reserve-vram 1` was verified to solve the problem on all three models (suite 20f, groups `next_rv__*`). city96 loads none of them, so it cannot be compared. With molbal the Qwen-Image 2.1 Turbo image matches bit for bit ([RESULTS §8.1](RESULTS.md#81-new-models-from-official-templates-suite-16a)).

**Suggestion.** At least, recommend `--reserve-vram 1` for 4 GB cards in the README. Better: the loader should include a temporary buffer for dequantizing the largest layer in the model's memory estimate.

### N3. The mmap policy loses on a slow disk

**Symptom.** Models on a 5400 rpm HDD (~91 MB/s). Full time, s:

| Model | city96 / leejet | Next | Next `GGUF_RELEASE_MMAP=1` | **Next + patch 0001** |
|---|---|---|---|---|
| FLUX schnell Q8_0, 12.7 GB (cold, round 1 / 2) | 294 / 304 | 598 / 597 (138 s/step) | 297 / 290 | **291 / 295** (7.5 s/step) |
| LTX-2.5 Q4_K_M, 15.7 GB (full job; the decode runs out of memory after sampling) | 785 | 1719 | 894 | **885** |
| MiniMax H3 Q4_K, 11.4 GB | 331 (leejet) | 1066 | 422 | **330** |

**Cause.** `release_mmap_policy` decides to "keep the model in mmap" by RAM size only (`model_bytes < available × 0.8`). The weights that did not fit in the page cache are re-read from disk on every step. From NVMe that costs seconds; from an HDD, minutes. city96 pays for the slow disk once, at load time.

**Fix** — [patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch](patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch), +17/−2 lines in `nodes.py`:
- `storage_is_slow(path)` returns `comfy.storage.fast_storage(path) is False`. The detector exists in ComfyUI 0.42: True — NVMe PCIe ≥ 3.0 ×4, False — other disks, None — could not tell (for example, btrfs);
- if the disk is slow, `release_mmap_policy` copies the weights into RAM, as city96 does; with True/None the old RAM-based logic stays;
- `UnetLoaderGGUF` stores the file path in the patcher, and `clone()` carries it over.

**Verification** (suites 17d/17e, pack `next_fs`):
- on the HDD Next is level with city96;
- on NVMe the behaviour does not change (btrfs → None; control `next_fs__flux_nvme` — 69 s);
- the images match the previous Next bit for bit (12/12), and so does the MiniMax latent;
- 12/12 loader tests from the repository pass.

**Workaround without the patch:** `GGUF_RELEASE_MMAP=1`.

### N4. pytest fails on `gguf` master on Ampere

On `gguf` 0.17.1, 22/22 pass; on master (llama.cpp `ed2153e`, 2026-11-26), **21/22**. `test_compile_path` fails: master added the type F8_E4M3 (43), and Triton cannot do `fp8e4nv` on sm_86, so `compile_dequant` marks the compilation as failed. Eager F8_E4M3 dequantization matches gguf-py bit for bit, and images with master are the same as with 0.19.0.

**Suggestion.** Skip the fp8 types in `test_compile_path` on sm < 89, or do not compile them there. Also fix the README claim "…and master — all pass".

pytest report: `data/reports/pytest_next_E1_gguf-master.xml`.

### N5. IQ1/IQ2/IQ3 are not bit-for-bit with city96

city96 dequantizes IQ1–IQ3 through numpy in fp32 and then casts, while Next computes on the GPU directly in fp16/bf16. Both paths give exactly the gguf-py reference in fp32. In half precision they differ by one unit in the last place in 12–80% of the elements. Both are equally far from the bf16 original; neither is better. The result: 17 differences out of 286 pairs in the first round (PSNR 20–40 dB against city96).

This is not a bug but a different sequence of roundings. The README promises "bit for bit with upstream" without caveats, and in practice IQ1–IQ3 occur in Unsloth UD text encoders. Details: [RESULTS §1.2](RESULTS.md#12-why-iq1iq2iq3-differ).

### N6. A single non-reproducible mismatch

Z-Image Q8_0, prompt Z4, suite 04: once, Next differed from city96 (PSNR 24.5 dB). In a repeat (suite 11, 3 × 3 runs) all images matched city96 bitwise. In memory, node cache and job order the original run was no different. The cause was not found. [RESULTS §1.3](RESULTS.md#13-the-single-z-image-q8_0-z4-mismatch).

### O1. GGUF loaders do not tell ComfyUI the file path

For GGUF models, the ComfyUI log of every pack says `Model storage policy: fast_disk=False paths=[]`. The loaders do not call `comfy.storage.annotate_state_dict`, so the core does not know where the model comes from and always treats the disk as slow for DynamicVRAM. This is not a Next bug, but patch 0001 is a convenient place to pass the path as well.

---

## Trade-offs of the mmap policy (not bugs)

If the model is larger than 0.8 × free RAM, Next does not copy the weights and reads them from mmap. Usually that wins, but not everywhere:

| Where | Effect | Outcome |
|---|---|---|
| FLUX schnell Q8_0 (12.7 GB) | a step is 1.4–2.8× slower | the full time is still 2–4× shorter |
| Qwen-Image 20B Q3_K_M (9.7 GB), 1328², 8 steps | a step takes 25.0 s against 17.8 s with city96 | **loses**: 225 vs 193 s |
| HunyuanVideo 1.5 480p (4.8 GiB, with the text encoder already in RAM), 4 steps | the second step takes 67.5 s (paging in from mmap), then 36.6 s as for everyone; mean 46.9 vs 36.6 s | **loses**: 380 vs 310 s |
| Flux Q8_0 + LoRA | a step takes 10.7–12.5 s against 7.7–10.1 s (the LoRA patch on every step) | the full time is 1.3–3.4× shorter |
| HDD | see [N3](#n3-the-mmap-policy-loses-on-a-slow-disk) | loses 2–3× without the patch |

Wins of the same policy: 8 GB RAM without swap (Flux works only in Next), model switching (−30%), two-stage LTX (2.8×), Wan 14B (−14%). Details in [RESULTS §8](RESULTS.md#8-additional-checks-suites-1620-2728-november).

---

## Fixes written and verified during the test

Both patches are in [patches/](patches/). They were made on a copy of the repository in the bench; nothing was merged into the Next repository.

| Patch | Branch in the bench clone | Commit | Base | Fixes | Verification |
|---|---|---|---|---|---|
| [0001-mmap-policy-copy-to-RAM-on-slow-disk.patch](patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch) | `bench-fast-storage` | `46811d6` | `main@29360ec` | [N3](#n3-the-mmap-policy-loses-on-a-slow-disk) | suites 17d/17e: HDD level with city96, NVMe unchanged, images bit for bit |
| [0002-tekken-default_num_special_tokens.patch](patches/0002-tekken-default_num_special_tokens.patch) | `bench-tekken-fix` | `c654aa5` | `main@29360ec` | [N1](#n1-ministral-3--mistral-3-keyerror-default_num_special_tokens) | suite 20f: Ministral-3 encodes, ERNIE-Image generates |
| (fix to a fork) | `bench-fix-bias` in the blepping clone | `8b5182d` | blepping `feat_optimized_dequant@33b2cd7` | `UnboundLocalError: bias` in blepping | Anima works; other models — `mat1 and mat2 shapes` |

Applying them to Next:

```bash
cd ComfyUI/custom_nodes/ComfyUI-GGUF-Next
git am /path/to/patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch
git am /path/to/patches/0002-tekken-default_num_special_tokens.patch
```

`loader.py` is stored with CRLF line endings in the repository; patch 0002 keeps them.

The `--reserve-vram 1` flag for [N2](#n2-cuda-oom-during-dequantization-on-4-gb-ideogram-4-qwen-image-21) is a workaround, not a fix.

---

## Inaccuracies in the Next README

The full table with results for every claim is [CLAIMS.md](CLAIMS.md). In short, what the README should fix:

| README claim | What is actually true |
|---|---|
| LTX-2.5: "a step takes 547–580 s with upstream… 114–129 s with GGUF-Next" | This is the time of **the whole sampling** of 8 steps, not of one step. The speedup here is 2–3.7× (435–482 vs 129–229 s), not 4.2–5× |
| A model larger than RAM stays in mmap — this is faster | Only on a fast disk. On an HDD it is 2–3× slower (N3) |
| Bit-for-bit result with upstream | Except IQ1/IQ2/IQ3 (N5) |
| Text encoders: Mistral 3 | Does not load on ComfyUI ≥ 0.42 (N1) |
| 22 pytest cases pass on 0.13, 0.17.1, 0.19 and master | On master on RTX 30xx — 21/22 (N4) |
| Only Next encodes Qwen3-VL-32B on 4 GB; molbal and Nif00 — CUDA OOM | molbal and Nif00 encode too, including the template's long prompt. Next is the fastest (20 s vs 50 and 101) and the most frugal |
| Qwen2.5-VL-7B: ChrisColeTech — CUDA OOM | Does not reproduce: peak 3.3 GB, encoding bit for bit |
| Full LTX-2.5 on 4 GB | Works, but the template's decode tiles (512) run out of memory; 256 are needed |

---

## Problems of the forks

These are not problems of Next, but they explain the failures in the result tables.

| Pack | Problem | Where it shows |
|---|---|---|
| **city96** | No support for the architectures `gemma4`, `mistral3`, `gemma2`, `krea2`, Qwen3-VL-32B (taken for Mistral: `TypeError: the JSON object must be str…`), MiniMax H3, FLUX.3 klein, Ideogram 4, Qwen-Image 2.1 sd.cpp (`Unknown model architecture`) | 07a, 12b, 12c, 16a |
| city96 | **Reads Qwen3-VL incorrectly:** as a plain Qwen3, it returns 58×2560 (the last layer) instead of 55×30720 (12 layers). Because of that Qwen-Image 2.1 Turbo fails with a shape error (`normalized_shape=[4096] … 12288`) | 20d, 16a |
| city96 | IQ1–IQ3 are dequantized through numpy on the CPU: 24× slower on an IQ3 UNet and 4–5× on IQ text encoders. With newer `gguf`, TQ1_0 is even slower (11.4 → 14.5 s/step) | 03, 16b, 16c, 20d |
| leejet | Does not load Gemma 4, Qwen3-VL-32B (`size mismatch`). Requires the mmproj for Qwen3-VL 4B/8B | 07a, 12b, 16a |
| **molbal** | The image does not match city96 (5/89), and not because of the Triton backend: the same with `KQUANT_BACKEND=none`. Differs on Chroma, FLUX dev, FLUX.2 klein, Krea 2 | 01–05, 16a |
| molbal | **Black image (NaN/Inf)** on TQ1_0, TQ2_0 and one IQ2_XS | 16b |
| molbal | Does not load ERNIE, Neta Lumina, Qwen-Image 2.1 sd.cpp (OOM) | 16a |
| **Nif00** | The image matches city96 almost nowhere. The speedup and the difference disappear with `--disable-dynamic-vram` | 01–05, 09 |
| Nif00 | **Nondeterministic under memory pressure:** FLUX Q8_0 and LTX give PSNR 22–31 dB between two runs. When the model fits in memory, it is deterministic | 15a/b, 20c |
| Nif00 | **Black image (NaN/Inf)** on TQ1_0, TQ2_0, IQ2_XS | 16b |
| Nif00 | Gemma 4: `KeyError 'model.embed_tokens_per_layer.weight'`; MiniMax H3, FLUX.3 klein, Qwen-Image 2.1 sd.cpp: unknown arch. Keeps the text encoder in VRAM (peak 3.3–3.8 GB) | 07a, 12c, 16a, 20d |
| Nif00 | Loses all its advantage on an HDD: LTX 931 vs 103 s from NVMe; re-reads the model on every new prompt | 15a/b |
| blepping `feat_optimized_dequant` | `UnboundLocalError: bias` on every layer without a bias (Anima, Z-Image, Flux, Wan). With the bench's fix only Anima works; the rest fail with `mat1 and mat2 shapes cannot be multiplied`. With Triton the image does not match (10/67) | 01–06 |
| laksjdjf ComfyUI-GGUF-triton (dev) | `Unexpected architecture type: 'cosmos'` (Anima) | 01 |
| calcuis | TQ gives an image different from every other pack (PSNR 16 dB against city96); IQ4 UNets and IQ text encoders do not match city96; Qwen3-VL-32B — `size mismatch for model.embed_tokens.weight` | 03, 04, 12b, 16b |
| ChrisColeTech | `requirements.txt` is unsatisfiable (qwen-tts requires `transformers==4.57.3`, the pack `>=5.3`); needs OpenCV, which is not in the requirements; hard import of torchaudio, for which there is no wheel for torch 2.12. Qwen3-VL-32B — `size mismatch` | all |

---

## Environment problems

Problems of ComfyUI itself and of the environment, not of the packs. They show up the same way for everyone.

| Problem | Where | Workaround |
|---|---|---|
| No torchaudio wheel for torch 2.12; 2.11.1 fails with `undefined symbol` | ChrisColeTech | environment E1chris with torchaudio built from source |
| `SaveLatent` cannot save the combined LTX AV latent | 07b | the latents are split with `LTXVSeparateAVLatent` and saved separately |
| The LTX 640×352 VAE decode after sampling does not fit in 4 GB (the 22B model stays on the GPU) | 07b/07c, 15b, 17e | latents saved and compared directly, video produced in a separate process (suite 13) |
| Tiled LTX 1280×704 decode with the template's tiles 512/64/64/16 — OOM | 16d | tiles 256/32/32/8 |
| Wan 2.2 14B 640×640×81: one FFN activation of 886 MiB — OOM in every pack | 17a | 33 frames |
| NewBie Exp0.1 (stock loader) is nondeterministic between processes | 16a, 20g | packs are not compared on NewBie |
| On btrfs `comfy.storage.fast_storage` returns None (anonymous `st_dev`) | 17d | handled in patch 0001: None = fast |

---

## Test bench errors and how they were fixed

All of this was found and fixed before the results were published. The faulty runs were not deleted: they were moved to `data/runs_archive/` or `data/runs/<suite>/_old_*` and are excluded from the analysis.

| # | Error | Fix | Where the old data is |
|---|---|---|---|
| 1 | ChrisColeTech failed on import because of torchaudio in the test environment | a separate environment E1chris | `data/runs_archive/` |
| 2 | LTX: the first attempt failed on `SaveLatent` with an AV latent | latent split; the timings of the first attempt matched the repeat | `data/runs_archive/` |
| 3 | Three jobs with Qwen3-0.6B text encoders got the same name because of the dot in "0.6B" | renamed, rerun | `data/runs_archive/` |
| 4 | The microbenchmark at first did not measure city96's numpy path for IQ | added a measurement of the same path that runs during generation | — |
| 5 | The NVMe suite 15c once started in parallel with the HDD suite 15a (a bug in the chain script) | 15c stopped after a minute, its results deleted; group 15a `city96__z__r0` rerun | `data/runs_archive/15a_overlap/` |
| 6 | HunyuanVideo 1.5: the lightx2v LoRA was put on the `480p_t2v_cfg_distilled` model with shift 7, frames were overexposed | per the lightx2v model card: base model `480p_t2v`, 4 steps, CFG 1, shift 9; rerun in every pack | `data/runs/16a_models/_old_next__hv15_480p_cfgdistilled_shift7` |
| 7 | In the 20d analysis the pack suffix was added twice, so the text-encoder comparison table came out empty | fixed in `analyze2.py`; table in `data/reports/s20d_enc.json` | — |
| 8 | Suite 20g: the second NewBie repeat in the same server came from the ComfyUI cache (0.2 s), so a within-server comparison is meaningless | determinism checked across servers (20g vs 16a) | — |
| 9 | The number of bitwise-identical pairs in the second round was stated wrongly twice. First too high (107: IQ and NewBie were counted), then too low (81): `analyze2.py` did not compare Next with city96 in suite 16c (only `gguf` versions within a pack) and skipped the 16d job where the latent was saved and only the decode failed. The city96/leejet failure counts were also wrong | independent recount from the raw outputs (`verify/verify_claims.py`): **91/91**; failures: city96 and leejet 7 models each, Nif00 4, molbal 3 | — |
| 10 | The `/home` disk filled up during the second-round downloads | Wan 2.2 14B, Qwen-Image and HiDream taken as Q3_K_M instead of Q4_K_M | — |
| 11 | Re-checking every table with `verify_tables.py`, `verify_quality.py`, `verify_forks.py` showed that different tables had been computed differently: the warm step sometimes as a mean, sometimes as a median; across rounds sometimes the median, sometimes the mean; memory sometimes in GiB, sometimes in "thousands of MiB" | one rule for every table (mean of the steps without the first, median over jobs, GiB); every cell rebuilt from the data; 541 + 97 checks pass. What changed noticeably: Next on HunyuanVideo 1.5 — 46.9 instead of 36.7 s/step, the second step pages the model in from mmap; the median hid this | — |
| 12 | Microbenchmark, Q4_K row: the city96 and molbal values were swapped (city96 4.37 ms, molbal 3.90; the report had them the other way round); city96 Q6_K is 5.91, not 5.23 ms | fixed from `data/reports/microbench/*.json` | — |
| 13 | The Z-Image row of §3.2 was taken from suite 09 (flags) instead of 04; the LTX column on the HDD in §8.11 was labelled "sampling" although it holds the full job time; "total" in the MiniMax table of §6.1 meant the sampling time | source and labels fixed | — |
| 14 | The fork identity counts in §6 were computed over the quality suites (01, 03–06, 08, 10), but this was not stated | stated above the table | — |

More on the limitations of the test: [methodology](METHODOLOGY.md#limitations-and-test-bench-errors).
