# Results

**English** · [Русский](ru/RESULTS.md)

[← Back to contents](README.md) · [Methodology and legend](METHODOLOGY.md#how-to-read-the-tables) · [Models](MODELS.md) · [Suites](SUITES.md) · [Problems](ISSUES.md)

Next — `29360ec` (v0.1.0 + 1 commit), compared with city96 `6ea2651` and the forks; RTX 3050 Laptop 4 GB, 15 GB RAM; ComfyUI 0.42.1, torch 2.12.1 unless stated otherwise. Symbols and metrics are explained in the [methodology](METHODOLOGY.md#how-to-read-the-tables). Every speed, memory and quality number below is recomputed from the raw data by the scripts in `verify/` ([REPRODUCE.md](REPRODUCE.md)).

## Contents

- [1. Quality: Next vs city96](#1-quality-next-vs-city96)
  - [1.1 Bit-exact match per suite](#11-bit-exact-match-per-suite)
  - [1.2 Why IQ1/IQ2/IQ3 differ](#12-why-iq1iq2iq3-differ)
  - [1.3 The single Z-Image Q8_0 Z4 mismatch](#13-the-single-z-image-q8_0-z4-mismatch)
- [2. Quant quality vs the original (same for city96 and Next)](#2-quant-quality-vs-the-original-same-for-city96-and-next)
- [3. Speed](#3-speed)
  - [3.1 Anima, 3 interleaved rounds, warm step (s/step)](#31-anima-3-interleaved-rounds-warm-step-sstep)
  - [3.2 Other models (warm s/step; full job time)](#32-other-models-warm-sstep-full-job-time)
  - [3.3 LTX-2.5 22B Q4_K_M (15.7 GB file, 15 GB RAM), 640×352, 97 frames, 8 steps of stage 1](#33-ltx-25-22b-q4_k_m-157-gb-file-15-gb-ram-640352-97-frames-8-steps-of-stage-1)
  - [3.4 IQ quants in full generation (Anima 1024×1024, s/step)](#34-iq-quants-in-full-generation-anima-10241024-sstep)
  - [3.5 Launch flags (Anima Q4_K_M 1024×1024, warm s/step)](#35-launch-flags-anima-q4_k_m-10241024-warm-sstep)
- [4. compile_dequant in Next](#4-compile_dequant-in-next)
- [5. Dequantization microbenchmark](#5-dequantization-microbenchmark)
- [6. Forks: compatibility and problems found](#6-forks-compatibility-and-problems-found)
  - [6.1 The other rows of the README compatibility table (suites 12a–12d)](#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d)
  - [6.2 Full MiniMax H3 template with turbo LoRA (suite 14)](#62-full-minimax-h3-template-with-turbo-lora-suite-14)
- [7. Models on a slow disk (suites 15a/15b/15c)](#7-models-on-a-slow-disk-suites-15a15b15c)
  - [7.1 Results (full job time, s; mean over rounds)](#71-results-full-job-time-s-mean-over-rounds)
  - [7.2 What happens](#72-what-happens)
  - [7.3 What to fix in Next](#73-what-to-fix-in-next)
- [8. Additional checks (suites 16–20, 27–28 November)](#8-additional-checks-suites-1620-2728-november)
  - [8.1 New models from official templates (suite 16a)](#81-new-models-from-official-templates-suite-16a)
  - [8.2 Text encoders on their own (suite 20d)](#82-text-encoders-on-their-own-suite-20d)
  - [8.3 Next bug: Ministral-3 / ERNIE-Image does not load](#83-next-bug-ministral-3--ernie-image-does-not-load)
  - [8.4 Out of VRAM on Ideogram 4 and Qwen-Image 2.1](#84-out-of-vram-on-ideogram-4-and-qwen-image-21)
  - [8.5 Ultra-low quants: TQ1_0, TQ2_0, IQ2_XS, IQ2_XXS, IQ1_S (suite 16b)](#85-ultra-low-quants-tq1_0-tq2_0-iq2_xs-iq2_xxs-iq1_s-suite-16b)
  - [8.6 Advanced loader options: patch_on_device and patch_dtype (suite 16b)](#86-advanced-loader-options-patch_on_device-and-patch_dtype-suite-16b)
  - [8.7 gguf versions (suite 16c and pytest)](#87-gguf-versions-suite-16c-and-pytest)
  - [8.8 Wan 2.2 T2V A14B: two models larger than RAM (suite 17a)](#88-wan-22-t2v-a14b-two-models-larger-than-ram-suite-17a)
  - [8.9 Switching models in one server (suite 17b)](#89-switching-models-in-one-server-suite-17b)
  - [8.10 A machine with 8 GB RAM (suite 17c)](#810-a-machine-with-8-gb-ram-suite-17c)
  - [8.11 The HDD fix: checking fast_storage (suites 17d/17e)](#811-the-hdd-fix-checking-fast_storage-suites-17d17e)
  - [8.12 LoRA (suite 18a)](#812-lora-suite-18a)
  - [8.13 Full MiniMax H3 template in other packs (suite 18b)](#813-full-minimax-h3-template-in-other-packs-suite-18b)
  - [8.14 Speed over three rounds (suite 20a)](#814-speed-over-three-rounds-suite-20a)
  - [8.15 FLUX quant quality vs bf16 (suite 20b)](#815-flux-quant-quality-vs-bf16-suite-20b)
  - [8.16 Nif00 determinism (suite 20c)](#816-nif00-determinism-suite-20c)
  - [8.17 CPU (suite 20e)](#817-cpu-suite-20e)
  - [8.18 LTX-2.5 in full, two stages (suite 16d)](#818-ltx-25-in-full-two-stages-suite-16d)
  - [8.19 What could not be tested](#819-what-could-not-be-tested)

---

## 1. Quality: Next vs city96

### 1.1 Bit-exact match per suite

| Suite | What was tested | Identical to city96 |
|---|---|---|
| 01 Anima | 7 quants (Q8_0…Q3_K_M) × 5 prompts × 2 seeds, 1024²; + 512², 832×1216, 1344×768, 1536² | **86 / 86** |
| 02 Anima speed | 13 jobs × 3 rounds | **39 / 39** |
| 03 Anima, options | Q2_K; Advanced `dequant_dtype` (default/target/fp32/fp16/bf16); LoRA; base 30 steps cfg 4; GGUF text encoders Qwen3-0.6B Q8_0/Q4_K_M/IQ4_XS; BF16-GGUF; IQ4_XS/IQ4_NL synth. | **31 / 31** |
| 03 | IQ3_M, IQ3_XXS synth. | 0 / 4 (see [§1.2](#12-why-iq1iq2iq3-differ)) |
| 04 Z-Image | 6 quants (Q8_0…Q2_K) × 4 prompts; 3 resolutions; Qwen3-4B text encoders Q8_0/Q4_K_M/UD-Q4_K_XL/IQ4_XS | **34 / 34** |
| 04 | text encoders UD-IQ3_XXS/IQ2_M/IQ2_XXS/IQ1_M/IQ1_S | 0 / 10 (see [§1.2](#12-why-iq1iq2iq3-differ)) |
| 04 | Z-Image Q8_0, prompt Z4 | 0 / 1 — does not reproduce, see [§1.3](#13-the-single-z-image-q8_0-z4-mismatch) |
| 05 FLUX schnell | Q2_K/Q4_K_S/Q8_0 × 3 prompts, T5 Q8_0/Q4_K_M | **10 / 10** |
| 06 Wan 2.2 5B | Q8_0/Q4_K_M/Q3_K_S, 832×480×33, 20 steps, UMT5 GGUF | **4 / 4** |
| 07 LTX-2.5 22B | video and audio latent after 8 steps, 2 rounds | **2 / 2** |
| 08 torch 2.9 / gguf 0.13 | Anima, IQ synth., Z-Image text encoders | 11 / 13 (2 differences — IQ3/IQ2) |
| 09 flags | default, `--disable-dynamic-vram`, `--lowvram`, `--novram`, `--fast-disk`, the Next author's working flags (`--cuda-malloc --fast --dont-upcast-attention --async-offload 6`) | **30 / 30** |
| 10 ComfyUI 0.46.0 | Anima, Z-Image, text encoders | 12 / 13 (1 difference — IQ2_XXS) |
| 11 repeats | 3 jobs × 3 repeats | **9 / 9** |
| **Total** | | **268 / 286**; without IQ1–IQ3 — **268 / 269** |

**BF16-GGUF control.** The unquantized Anima weights in GGUF format give an image bitwise equal to the stock `Load Diffusion Model` with safetensors. Checked in city96, Next, molbal and Nif00. The GGUF loading path itself introduces no error.

### 1.2 Why IQ1/IQ2/IQ3 differ

The microbenchmark ([§5](#5-dequantization-microbenchmark)) shows that **all** kernels of all packs are bitwise equal to the reference `gguf.quants.dequantize` in fp32. The difference appears when dequantizing directly to fp16/bf16.

This was checked on IQ3_XXS, IQ3_S, IQ2_XXS, IQ4_XS and Q4_K tensors. When Next computes directly in fp16, the result differs from "compute in fp32 and cast to fp16" in 12–74% of the elements, and in bf16 in 29–80%. Every difference is in the last bit. city96's own torch kernels behave in exactly the same way. That is why on Q4_K and IQ4, where city96 also uses torch, the images match, while on IQ1–IQ3, where city96 uses numpy, they do not.

How far each path is from the bf16 original, median PSNR, dB:

| File | city96 | Next |
|---|---|---|
| Anima IQ3_M synth. (A1 / A3) | 4.21 / 10.64 | 4.19 / 10.60 |
| Anima IQ3_XXS synth. (A1 / A3) | 5.87 / 8.33 | 6.02 / 8.28 |
| Z-Image, text encoder UD-IQ2_M | 15.55 | 15.33 |
| Z-Image, text encoder UD-IQ1_S | 11.02 | 11.02 |
| Z-Image, text encoder UD-IQ3_XXS | 16.64 | 16.62 |

Neither path is better than the other. There is no bug; it is a different sequence of roundings.

### 1.3 The single Z-Image Q8_0 Z4 mismatch

This is one job out of 45 in suite 04. That time the Next image differed from city96 (PSNR 24.5 dB).

To check, the job was repeated in a separate suite 11: 3 times in city96 and in Next, plus two more jobs. All 18 images are bitwise identical and match city96. In memory, node cache and job order the original run was no different from city96's. The cause was not found.

This is the only such case in about 500 Next generations. Over the same time city96 never differed from leejet or RealRebelAI.

---

## 2. Quant quality vs the original (same for city96 and Next)

### Anima turbo v1.1, 1024×1024, 8 steps, median of 10 images (5 prompts × 2 seeds)

| Quant | PSNR, dB | SSIM | LPIPS |
|---|---|---|---|
| Q8_0 | 18.9 | 0.80 | 0.11 |
| Q6_K | 16.4 | 0.66 | 0.23 |
| Q5_K_M | 13.7 | 0.53 | 0.35 |
| Q5_0 | 13.5 | 0.53 | 0.38 |
| Q4_K_M | 13.2 | 0.46 | 0.47 |
| Q4_0 | 11.8 | 0.38 | 0.52 |
| Q3_K_M | 10.0 | 0.34 | 0.67 |
| Q2_K (city96 tools) | 5.4–7.9 | 0.04–0.07 | 0.77 |

Anima base, 30 steps, cfg 4: Q8_0 — PSNR 20.9–22.1, LPIPS 0.07–0.10. With LoRA: Q8_0 — 20.7–24.4.

### Z-Image Turbo, 1024×1024, median of 4 prompts

| Quant | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Q8_0 | 24.0 | 0.90 | 0.08 |
| Q5_K_M | 21.3 | 0.81 | 0.12 |
| Q4_K_M | 18.2 | 0.70 | 0.21 |
| Q3_K_M | 15.3 | 0.56 | 0.33 |
| Q4_0 | 14.1 | 0.54 | 0.34 |
| Q2_K | 13.8 | 0.48 | 0.45 |

The Qwen3-4B GGUF text encoder with a Q4_K_M UNet, median of 2 prompts. Reference: bf16 UNet + bf16 text encoder:

| Text encoder | PSNR | LPIPS |
|---|---|---|
| Q8_0 | 21.5 | 0.15 |
| Q4_K_M | 19.5 | 0.20 |
| UD-Q4_K_XL | 19.2 | 0.21 |
| IQ4_XS | 18.9 | 0.22 |
| UD-IQ3_XXS | 16.6 | 0.32 |
| UD-IQ2_M | 15.5 | 0.38 |
| UD-IQ2_XXS | 14.0 | 0.46 |
| UD-IQ1_M | 12.3 | 0.54 |
| UD-IQ1_S | 11.0 | 0.68 |

**Wan 2.2 5B** against fp16: Q8_0 — PSNR 20.6, LPIPS 0.17; Q4_K_M — 16.9 / 0.31; Q3_K_S — 14.6 / 0.39.

### Noise floor

Why does even Q8_0 differ "a lot" from bf16? The same bf16 through the stock ComfyUI loader on **torch 2.9.1** against **torch 2.12.1** gives PSNR 15.7 / 16.1 / 24.9 dB (3 images). So changing the torch version changes the image of an 8-step turbo model about as much as quantizing to Q8_0. Quantized models on torch 2.9 vs 2.12 differ by 21–24 dB, the same in city96 and Next.

ComfyUI 0.46.0 vs 0.42.1 with the same torch version gives bitwise identical images in every pack, including stock.

Conclusion: on few-step models, PSNR against the original says little about the "quality" of a quant. It is rather a measure of the model's own sensitivity. Packs can be compared with each other only within the same environment, as done here.

---

## 3. Speed

### 3.1 Anima, 3 interleaved rounds, warm step (s/step)

The rounds differ by less than 0.5%, so the differences below are real.

| Config | city96 | **Next** | leejet | molbal | molbal without backend | Nif00 | blepping+Triton* |
|---|---|---|---|---|---|---|---|
| Q4_K_M 512² | 0.683 | **0.617 (+11%)** | 0.685 | 0.691 | 0.683 | 0.416 (+64%) | 0.421 (+62%) |
| Q4_K_M 1024² | 1.750 | **1.691 (+3.5%)** | 1.751 | 1.891 | 1.885 | 1.626 (+8%) | 1.495 (+17%) |
| Q3_K_M 1024² | 1.857 | **1.736 (+7%)** | 1.853 | 1.679 (+11%) | 1.997 | 1.601 (+16%) | 1.490 (+25%) |
| Q8_0 1024² | 1.503 | **1.503 (0%)** | 1.503 | 1.631 | 1.631 | 1.600 | 1.494 |
| for comparison: bf16 safetensors (stock), 1024² | | | | | | | 1.23–1.36 |

\* blepping with the bench's one-line fix; the original crashes, see [§6](#6-forks-compatibility-and-problems-found).

Next's peak VRAM is not higher than city96's: the maximum is 2970 MiB for both. Nif00 is 25% higher (up to 3716 MiB).

### 3.2 Other models (warm s/step; full job time)

| Model | city96 | **Next** | leejet | molbal | Nif00 |
|---|---|---|---|---|---|
| Z-Image Q4_K_M 1024² | 5.38 | **5.35** | — | 5.59 | 4.11 |
| FLUX schnell Q2_K 1024² | 7.07–7.10 | **7.06–7.14** | 7.06–7.10 | 6.91–6.98 | 4.56–4.72 |
| FLUX schnell Q4_K_S 1024² | 7.54–7.61 | **7.58–11.85** | 7.55–7.57 | 8.15 | 4.74–4.80 |
| FLUX Q4_K_S, full time of 3 jobs | 244 s | **134 s** | 259 s | 209 s | 89 s |
| FLUX schnell Q8_0 (12.7 GB) 1024² | 7.53–7.57 | **10.3–21.5** | 7.56 | 7.40 | 6.29 |
| FLUX Q8_0, full time of 3 jobs | 618 s | **241 s** | — | — | — |
| Wan 2.2 5B Q4_K_M, 832×480×33 | 6.34 | **6.31** | 6.31 | 6.49 | 5.68 |
| Wan Q4_K_M, full job time | 193 s | **177 s** | 221 s | 226 s | 178 s |

FLUX Q8_0 shows the trade-off of the mmap policy. The model is close to the RAM size, and Next does not copy it into memory. Its sampling step is slower (weights are read in from disk), but the copying and the swapping disappear: the full time is 2.6× shorter, and the regular RAM peak is 4.4 GB against 10.6 GB for city96.

### 3.3 LTX-2.5 22B Q4_K_M (15.7 GB file, 15 GB RAM), 640×352, 97 frames, 8 steps of stage 1

The conditions are the same for all packs: the same conditioning (Gemma 4, encoded once), the "automatic" memory mode.

| Pack | Sampling | Steps, s | Regular RAM, peak | Read back from swap | Latent vs city96 |
|---|---|---|---|---|---|
| city96, round 1 / 2 | 482 / 435 s | 115, 72, 62, 53, 50, 43, 43, 43 | 10.6 GB | 22.8 GB | — |
| **Next, round 1 / 2** | **129 / 229 s** | 21, 22, 14, 14, 15, 15, 15, 14 | **5.2 GB** | **0.3–0.5 GB** | **bit for bit** |
| Next, `GGUF_RELEASE_MMAP=1` | 554 s | 117, 73, 69, 61, … | 10.6 GB | 30.2 GB | bit for bit |
| leejet | 600 s | | 10.1 GB | 31.0 GB | bit for bit |
| molbal | 451 s | | 11.0 GB | 22.7 GB | bit for bit |
| Nif00 | 80 s | 24, 8, 8, 9, 8, … | 11.3 GB | 1.2 GB | differs (rel L2 0.58) |

- In the second round Next's last 2 steps slowed down to 56–73 s: the OS evicted part of the page cache. The speed of such a model depends on the disk and on free memory; the README warns about this.
- The final VAE decode did not fit into 4 GB of VRAM in any pack (the 22B model stays on the GPU). This does not affect the comparison: the latents were saved and compared directly. The video with audio was produced later in a separate process (suite 13): VAE decode of the saved latents with tiles 256/32 and 32 frames. With 512 tiles the VAE does not fit into 4 GB even without the model. The finished files are in `data/videos/07_ltx25/`.
- The first attempt at this suite failed on `SaveLatent` (it cannot save a combined AV latent). Its timings match the repeat and are kept in `data/runs_archive/`.

### 3.4 IQ quants in full generation (Anima 1024×1024, s/step)

| Pack | IQ4_XS | IQ4_NL | IQ3_M synth. | IQ3_XXS synth. | Q2_K |
|---|---|---|---|---|---|
| city96 | 2.08 | 1.94 | 46.8 | 49.7 | 1.80 |
| leejet | 1.92 | 1.80 | 33.7 | 35.1 | 1.67 |
| RealRebelAI | 1.93 | 1.80 | 37.7 | 42.5 | 1.67 |
| calcuis | 1.96 | 1.88 | 3.55 | 3.51 | 1.70 |
| ChrisColeTech | 1.76 | 1.76 | 3.06 | 3.11 | 1.65 |
| molbal | 2.04 | 1.93 | 3.20 | 3.27 | 1.81 |
| **Next** | **1.78** | **1.76** | **1.94** | **2.03** | **1.65** |
| Nif00 | 1.63 | 1.64 | 1.64 | 1.67 | 1.60 |

### 3.5 Launch flags (Anima Q4_K_M 1024×1024, warm s/step)

| Flags | city96 | Next | Nif00 | molbal |
|---|---|---|---|---|
| default (DynamicVRAM) | 1.745 | 1.686 | 1.622 | 1.884 |
| `--disable-dynamic-vram` | 1.739 | 1.680 | 1.738 | 1.880 |
| `--lowvram` | 1.741 | 1.684 | 1.740 | 1.883 |
| `--novram` | 2.015 | 2.007 | 2.006 | 2.388 |
| the Next author's working flags (`--cuda-malloc --fast --dont-upcast-attention --async-offload 6`) | 1.522 | 1.456 | 1.264 | 1.528 |
| `--fast-disk` | 1.746 | 1.682 | 1.612 | 1.884 |

**Conclusions:**
- **Next.** Next's gain holds with every flag except `--novram`.
- **Nif00.** Its speedup exists only with DynamicVRAM. Without DynamicVRAM it equals city96 both in speed and in the image: 15 of 15 bitwise identical with `nodyn`/`lowvram`/`novram`.
- **Z-Image Q4_K_M** (the same groups, 2 jobs each):
  - Next and city96 are equal with every flag: 5.34–5.37 s/step; with `--novram` 5.68–5.69, with the author's working flags 4.25–4.26.
  - Nif00 with DynamicVRAM (default and `--fast-disk`) — 4.10–4.13, with the working flags 3.06; without DynamicVRAM, the same as the others (5.35–5.36).
- **ComfyUI flags and the image.** `--lowvram`, `--novram` and the author's working flags change the image the same way in every pack; this is a property of ComfyUI (`--fast` etc.), not of the pack.

---

## 4. `compile_dequant` in Next

| | Without compilation | `compile_dequant=True` |
|---|---|---|
| Anima Q4_K_M 1024², s/step | 1.690 | 1.679–1.691 |
| First step of the first job | 2.6 s | 13.5 s (compilation) |
| Image vs the regular path | — | seed 1234: bit for bit; seed 42: differs (LPIPS 0.25) |

There is no speedup in full Anima generation. Dequantization is not the bottleneck there: the step is bound by matmuls, and dequant under DynamicVRAM takes a small share. The kernels themselves get 4–10× faster, see [§5](#5-dequantization-microbenchmark). The README honestly describes the change in image details.

---

## 5. Dequantization microbenchmark

Time to dequantize one tensor to fp16 on an RTX 3050, ms, median of 30 runs (3 for the slow IQ ones). The tensors are the largest 2-D tensors of each type from the Anima, Qwen3-4B UD and Flux files.

| Type (elements) | city96 | **Next** | Next + compile | molbal | Nif00 | blepping Triton |
|---|---|---|---|---|---|---|
| Q8_0 (33M) | 1.07 | 1.07 | 0.82 | 1.07 | 1.07 | 0.59 |
| Q6_K (33M) | 5.91 | 5.21 | 2.08 | 5.23 | 5.23 | 0.59 |
| Q5_K (33M) | 5.27 | 5.25 | 0.81 | 5.27 | 5.27 | 0.55 |
| Q4_K (38M) | 4.37 | 3.90 | 1.10 | 3.90 | 4.45 | 0.58 |
| Q3_K (33M) | 5.72 | 5.67 | 0.62 | 5.71 | 5.71 | 0.49 |
| Q2_K (33M) | 3.82 | 3.32 | 0.89 | 3.81 | 3.81 | 0.47 |
| IQ4_XS (33M) | 6.29 | 5.78 | 0.60 | 6.31 | 6.30 | 6.29 |
| IQ4_NL (33M) | 5.86 | 5.43 | 0.66 | 5.44 | 5.46 | 5.86 |
| IQ3_XXS (33M) | **888 (numpy)** | **10.5** | 3.09 | 7.1 | 7.2 | 721 (numpy) |
| IQ3_S (33M) | 862 (numpy) | 9.0 | 2.72 | 6.7 | 6.7 | 706 (numpy) |
| IQ2_XXS (25M) | 505 (numpy) | 14.1 | 1.72 | 15.5 | 15.2 | 416 (numpy) |
| IQ2_S (25M) | 572 (numpy) | 11.9 | 1.73 | 14.5 | 13.8 | 425 (numpy) |
| IQ1_M (25M) | 411 (numpy) | 9.9 | 1.21 | 362 (numpy) | 11.8 | 521 (numpy) |
| IQ1_S (25M) | 426 (numpy) | 11.4 | 0.39 | 316 (numpy) | 11.1 | 378 (numpy) |

For the IQ types, the blepping Triton column shows the time of its regular (numpy) path: the Triton build has no IQ kernels (`KeyError`).

Accuracy: **all** kernels of all packs are bitwise equal to the gguf-py reference in fp32. This includes the numpy fallback path, Next's compiled kernels and blepping's Triton kernels.

**Next's own tests** (`pytest`, CUDA + `GGUF_TEST_COMPILE=1` + ComfyUI integration) — 22 of 22 pass:
- on E1: torch 2.12, gguf 0.19;
- on E2: torch 2.9, gguf 0.13.

---

## 6. Forks: compatibility and problems found

The "identical to city96" count is over the bitwise identical jobs of the quality suites 01, 03–06, 08, 10. The speed suite 02 and the flags suite 09 are not counted; in 09 Nif00 without DynamicVRAM matches 15 of 15, see [§3.5](#35-launch-flags-anima-q4_k_m-10241024-warm-sstep).

| Pack | Works | Identical to city96 | Speed vs city96 | Notes |
|---|---|---|---|---|
| **Next** | everything, including Gemma 4 (LTX-2.5) | yes (except IQ1–3: rounding) | +0…11%; IQ 24×; models > RAM 2–4× | |
| leejet | everything except Gemma 4 | yes, 85 / 85 | 0% (IQ3 slightly faster) | differs from city96 in loading sd.cpp files (not part of this test) |
| RealRebelAI | everything tested | yes, 77 / 77 | 0% | |
| Vantage | Anima | yes, 18 / 18 | 0% | essentially a copy of city96 |
| calcuis | everything tested (its own node names) | yes on regular quants; no on IQ4 UNets and IQ text encoders | ~0%, IQ3 13× faster than city96 | |
| ChrisColeTech | after manual setup | yes, except IQ1–3 text encoders (like Next) | ~0%, IQ3 15× faster than city96 | see below |
| molbal | everything, including Gemma 4 | **no** (5 / 89) | −8…+11% | the difference is not from the Triton backend: with `KQUANT_BACKEND=none` the image is the same |
| Nif00 | everything except Gemma 4 (`KeyError`) | **no** (4 / 107); yes without DynamicVRAM | **+8…64%**, LTX 5–6×, Flux 1.5× | more VRAM; the speedup and the difference disappear with `--disable-dynamic-vram` |
| blepping feat_optimized_dequant | **no** | — | — | `UnboundLocalError: bias` on every layer without a bias (Anima, Z-Image, Flux, Wan) |
| └ with the bench's fix, without Triton | Anima only | yes, 50 / 50 | 0% | Z-Image, Flux, Wan: `mat1 and mat2 shapes cannot be multiplied` |
| └ with the bench's fix + Triton | Anima only | no (10 / 67) | **+17…62%** | the fastest kernels, but the branch is clearly work in progress |
| laksjdjf ComfyUI-GGUF-triton (dev) | not for Anima | — | — | `Unexpected architecture type: 'cosmos'`; other models were not tested |

**Gemma 4 12B encoding (LTX-2.5):**
- city96 and leejet: `Unexpected text model architecture 'gemma4'`;
- Nif00: `KeyError 'model.embed_tokens_per_layer.weight'`;
- Next and molbal work.

**ChrisColeTech in detail:**
- `requirements.txt` is unsatisfiable: qwen-tts requires `transformers==4.57.3`, the pack itself `>=5.3`.
- It needs OpenCV, which is not in the requirements.
- The pack imports torchaudio at startup, and there is no torchaudio wheel for torch 2.12 (2.11.1 fails with `undefined symbol`). Because of that the whole pack does not load. In the working environment of the Next author torchaudio is built from source; that build was used for the test (editable `.pth`).

### 6.1 The other rows of the README compatibility table (suites 12a–12d)

The check works as for LTX:
- the text encoder runs in each pack, the conditioning is saved per pack and compared bitwise;
- the diffusion model samples from the same conditioning (encoded by Next) and the same empty AV latent;
- the output latent is saved and compared.

The workflows follow the official templates `image_qwen_image` (text encoder) and `video_minimax_h3_t2v`.

**Qwen2.5-VL-7B Q4_K_M** (+ mmproj in the folder), the Qwen-Image text encoder. Default mode, 2 prompts:

| Pack | Loads | Conditioning vs city96 | VRAM, peak |
|---|---|---|---|
| city96 | ✅ | — | 1.2 GB |
| **Next** | ✅ | **bit for bit** | 1.2 GB |
| leejet | ✅ | bit for bit | 1.2 GB |
| molbal | ✅ | bit for bit | 1.2 GB |
| ChrisColeTech | ✅ (README: "CUDA OOM") | bit for bit | 3.3 GB |
| calcuis | ✅ | bit for bit | 1.2 GB |
| RealRebelAI | ✅ | bit for bit | 1.2 GB |
| Nif00 | ✅ | differs (rel L2 1.1·10⁻³) | 3.3 GB |

**Qwen3-VL-32B UD-Q2_K_XL** (9.6 GB + BF16 mmproj 1.2 GB), the MiniMax H3 text encoder, through the template node `MiniMaxH3ImageToVideo`:

| Pack | Default (4 GB VRAM) | `--novram` (CPU) | Error |
|---|---|---|---|
| city96 | ❌ | ❌ | `TypeError: the JSON object must be str…` (takes the model for Mistral) |
| leejet | ❌ | ❌ | `size mismatch for model.layers.0.input_layernorm.weight` |
| ChrisColeTech | ❌ | ❌ | `size mismatch for model.layers.0.input_layernorm.weight` |
| calcuis | ❌ | ❌ | `size mismatch for model.embed_tokens.weight` |
| **Next** | ✅ 20 s, VRAM 1.8 GB, RAM 3.6 GB | ✅ 110 s | |
| molbal | ✅ 101 s, VRAM 2.7 GB, RAM 11.5 GB | ✅ 101 s | |
| Nif00 | ✅ 50 s, VRAM 3.0 GB, RAM 6.8 GB | ✅ 89 s | |

The short prompt is 47 tokens, the long prompt of the official template 388 tokens. Next, molbal and Nif00 handled both in the default mode.

There is no comparison with city96 here: city96 does not load this model. The conditioning of molbal and Nif00 differs from Next's by rel L2 ≈ 1·10⁻⁴ (Nif00 in the default mode: 3·10⁻³). Next on GPU vs on CPU differs by 1.4·10⁻⁶.

**MiniMax H3 pruned Q4_K** (an sd.cpp file without metadata, 11.4 GB). Sampling 608×352, 22 frames, 8 steps res_multistep, without the turbo LoRA (shortened to save time):

| Pack | Loads | Sampling, s/step (warm) | Regular RAM, peak | Video and audio latent vs Next |
|---|---|---|---|---|
| city96 | ❌ `Unknown model architecture` | | | |
| Nif00 | ❌ `Unknown model architecture` | | | |
| **Next** | ✅ | 9.3 (sampling 78 s) | **1.2 GB** | — |
| Next, `GGUF_RELEASE_MMAP=1` | ✅ | 8.8 (sampling 85 s) | 9.8 GB | bit for bit |
| leejet | ✅ | 8.8 (sampling 82 s) | 9.8 GB | bit for bit |
| ChrisColeTech | ✅ | 8.8 (sampling 81 s) | 10.0 GB | bit for bit |
| calcuis | ✅ | 8.8 (sampling 84 s) | 9.6 GB | bit for bit |
| molbal | ✅ | 10.2 (sampling 94 s) | 9.5 GB | bit for bit |

The 11.4 GB model still fits in RAM (swap is barely touched), so the steady step is the same for everyone — 8.8 s, except molbal (10.2 s). Next's mean is higher (9.3 s) because its first warm steps (11.7 and 9.0 s) page the weights in from mmap; Next's sampling as a whole is still the shortest (78 s). Next uses 1.2 GB of regular RAM instead of 10.

### 6.2 Full MiniMax H3 template with turbo LoRA (suite 14)

The whole `video_minimax_h3_t2v` workflow as one graph, the way a user runs it with "Enable Lightning LoRA" switched on. All settings come from the template:
- the prompt (a rooftop chase, 388 tokens) and seed 757358688076805;
- ResolutionSelector 0.4 MP 16:9 = **864×480**, duration 5 s = **124 frames**;
- LoRA `minimax_h3_fl2v_turbo_8step_v1.0` (lightx2v), strength 1.0, **8 steps** res_multistep/simple, BasicGuider;
- VAEDecode + VAEDecodeAudio, CreateVideo 24 fps.

Only the model files were swapped: UNet — GGUF Q4_K instead of int8_convrot, text encoder — Qwen3-VL-32B UD-Q2_K_XL GGUF instead of nvfp4, video VAE — fp16 instead of int8_convrot. Pack — Next.

| Stage | Time |
|---|---|
| Text encoder load + encoding | 26 s |
| Sampling, 8 steps | 662 s (81.8–84.0 s/step) |
| VAE decode of video + audio | 93 s |
| **Total** | **783 s (13 min)** |

Peak VRAM 3.4 GB, regular RAM 6.2 GB. All LoRA keys were applied, with no `lora key not loaded` warnings. The result: 864×480, 124 frames, 5.17 s, stereo audio, `data/videos/12_minimax_h3/minimax_h3_TEMPLATE_turboLoRA8_Q4_K_864x480x124_next.mp4`. The template's storyboard is all there:
- pursuers in the rooftop doorway;
- a jump between towers with flying cars;
- a landing with a roll;
- the final silhouette mid-jump.

There is no comparison with other packs here. One run takes 13 minutes, and bitwise identity of MiniMax sampling between packs was already checked in [§6.1](#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d).

---

## 7. Models on a slow disk (suites 15a/15b/15c)

**Question.** Who is faster when the models sit on a slow disk:
- packs that copy the weights into RAM: city96, leejet, Next with `GGUF_RELEASE_MMAP=1`;
- Next, which keeps a model larger than free RAM in mmap and leaves the RAM free;
- the DynamicVRAM forks: Nif00, molbal.

**Disk.** The `MyFiles` disk is not an SSD but a **2.5″ HDD Samsung Spinpoint M8 (HN-M750MBB), 5400 rpm**, ext4. The kernel marks it as rotational; `dd` with `iflag=direct` shows 91 MB/s sequential read. For comparison, the NVMe Samsung PM991a (PCIe 3.0 ×4) reads about 20× faster. Swap is on NVMe in both cases.

**Method.** Only the diffusion models were copied to the HDD, into `models/diffusion_models/hdd/`. Text encoders, VAEs and conditioning stay on NVMe. The jobs are the same as in suites 04/05/07b/12c. Each (model, pack) pair runs on its own server, and the model file is evicted from the page cache before the start: the first job is a cold load from the disk. For images there is a second job with a different prompt on the same server ("warm"), two rounds with alternating packs. The NVMe control for images ran the same suite with the path without `hdd/` (15c). For video, the control is the 07b/07c/12c runs.

### 7.1 Results (full job time, s; mean over rounds)

| Model | Pack | NVMe cold | HDD cold | NVMe warm | HDD warm | Step on the HDD, s (mean from the 2nd) |
|---|---|---|---|---|---|---|
| **Z-Image Q8_0**, 7.2 GB (fits in RAM) | city96 | 58 | 170 | 50 | 51 | 5.3 |
| | **Next** | 57 | **170** | 50 | **51** | 5.3 |
| | Next `RELEASE_MMAP=1` | 59 | 171 | 51 | 51 | 5.3 |
| | Nif00 | 52 | 257 | 47 | 172 | 7.3 |
| **FLUX schnell Q8_0**, 12.7 GB (larger than 0.8 × free RAM) | city96 | 114 | 299 | 149 | 411 | 7.5 |
| | **Next** | **82** | **597** | **86** | **561** | **138** |
| | Next `RELEASE_MMAP=1` | 168 | 294 | 152 | 406 | 7.5 |
| | Nif00 | 47 | 377 | 38 | 191 | 12–24 |
| **LTX-2.5 Q4_K_M**, 15.7 GB, 8 steps | city96 | 455–503 | 785 | | | 54 |
| | **Next** | **139–239** | **1719** | | | **205** |
| | Next `RELEASE_MMAP=1` | 564 | 894 | | | 70 |
| | Nif00 | 103 | 931 | | | 73 |
| **MiniMax H3 Q4_K**, 11.4 GB, 8 steps | leejet (city96 does not load it) | 84 | 331 | | | 8.8 |
| | molbal | 95 | 340 | | | 10.2 |
| | **Next** | **79** | **1066** | | | **123** |
| | Next `RELEASE_MMAP=1` | 86 | 422 | | | 8.8 |

The full table — per round, with the first step, RAM peaks, major faults and swap-in — is in `data/reports/hdd.md`.

**Quality.** Images and latents from the HDD and from NVMe are bitwise identical for city96, Next, Next `RELEASE_MMAP=1`, leejet and molbal, in all 4 runs. With Nif00 on FLUX and LTX the image changes from run to run even on the same disk: PSNR between two runs of the same job is 22–31 dB. So Nif00 is nondeterministic, and the disk is not the cause.

### 7.2 What happens

1. **The model fits in RAM** (Z-Image). Next then copies the weights just like city96 (the policy is "copy if the model < 0.8 × free RAM"). The cold start of both is bound by the disk: 7.2 GB / 91 MB/s ≈ 80 s of reading, 170 s in total against 57. The warm run is the same, 51 s. No difference between the packs.
2. **The model is larger than free RAM** (Flux, LTX, MiniMax). Next does not copy the weights; about 10 GB of offloaded weights stay in mmap. Only part fits into the page cache — 4.6 GB on Flux, because T5 is in RAM too. The rest is re-read from disk on every step:
   - NVMe: +3–7 s per step, and Next still wins because it spends no time on swap;
   - HDD: +120–190 s per step.

   city96 and `RELEASE_MMAP=1` read the file once, on the first step (250–370 s on the HDD). After that they work from RAM and swap on NVMe at the same step speed as from NVMe (Flux 7.5 s, MiniMax 8.8 s).
3. **Outcome.** On an HDD, whoever copies the model into RAM and swap is faster. Next with the default policy is 2–3× slower than city96 and leejet on Flux, LTX and MiniMax. With `GGUF_RELEASE_MMAP=1` it is level with them: Flux 294 vs 299 s; LTX 894 vs 785 s, within the spread of LTX on NVMe; MiniMax 422 vs 331 s.
4. **Nif00 and molbal** (DynamicVRAM). Nif00 loses all of its advantage on the HDD: LTX 931 s against 103 s from NVMe. It also re-reads the model from disk on every new prompt, even for Z-Image (warm run 172 s against 51 s for the others). molbal behaves like leejet on MiniMax.

### 7.3 What to fix in Next

The decision to "keep in mmap" is made by RAM size only (`release_mmap_policy` in `nodes.py`: `model_bytes < available * 0.8`). Disk speed is not considered. ComfyUI 0.42 already has a detector, `comfy.storage.fast_storage(path)`:
- **True** — for NVMe on PCIe ≥ 3.0 ×4;
- **False** — for other disks (the HDD here is False);
- **None** — when it cannot tell, for example on btrfs, where files have an anonymous `st_dev`. Both NVMe partitions of this machine are btrfs, and it returns None for them.

The proposed change is minimal and breaks nothing on fast disks. It is implemented and verified; the results are in [§8.11](#811-the-hdd-fix-checking-fast_storage-suites-17d17e). If `fast_storage(path to the GGUF) is False`, copy the weights, as city96 does. With True or None keep the current RAM-based logic. For that, `GGUFModelPatcher` has to know the file path.

A side observation: for GGUF models, the ComfyUI log of every pack says `Model storage policy: fast_disk=False paths=[]`. The GGUF loaders do not call `comfy.storage.annotate_state_dict`, so the core does not know where the model comes from at all and always treats the disk as slow for DynamicVRAM.

---

## 8. Additional checks (suites 16–20, 27–28 November)

This covers everything that was left untested, or tested with too little data, after the first report: the remaining README claims, new models and text encoders, ultra-low quants, `gguf` versions, too little RAM, model switching, LoRA, repeated speed rounds, a bf16 reference for FLUX, determinism, CPU, full two-stage LTX and a check of the HDD fix. The method is the same as in the [methodology](METHODOLOGY.md). Summary tables for every job are in `data/reports/s16_20.md` and `data/reports/s16_20.json`, generated by `harness/analyze2.py`.

Within Next, everything still matches city96. On all 91 common jobs of suites 16–20 (without IQ1–IQ3 and NewBie; including the `GGUF_RELEASE_MMAP=1` variant, three `gguf` versions and the LTX job where only the final decode failed) Next is bit-for-bit identical to city96, without exception. Recount from the raw outputs: `python verify/verify_claims.py`. Three new problems of Next were found as well, see [§8.3](#83-next-bug-ministral-3--ernie-image-does-not-load), [§8.4](#84-out-of-vram-on-ideogram-4-and-qwen-image-21) and [§8.7](#87-gguf-versions-suite-16c-and-pytest).

### 8.1 New models from official templates (suite 16a)

The templates come from `comfyui_workflow_templates` 0.11.89, the prompts from the templates themselves. One model = one server with a cold page cache. A cell shows the full job time in seconds and the warm speed (s/step); the first prompt is a cold start.

| Model (GGUF, text encoder) | city96 | **Next** | leejet | molbal | Nif00 |
|---|---|---|---|---|---|
| ERNIE-Image Turbo Q4_K_M + Ministral-3 3B Base Q8_0 | ❌ `mistral3` | ❌ `KeyError` → ✅ 94 / 7.25 with the fix ([§8.3](#83-next-bug-ministral-3--ernie-image-does-not-load)) | ❌ `mistral3` | ❌ `mistral3` | ❌ `mistral3` |
| NetaYume Lumina v2plus Q4_K_M + Gemma 2 2B it Q8_0 | ❌ `gemma2` | ✅ 160 / 4.37 | ❌ `gemma2` | ❌ `gemma2` | ❌ `gemma2` |
| NewBie Exp0.1 (bf16, stock loader) + Gemma 3 4B Q8_0 + jina | ✅ 261 / 9.12 | ✅ 219 / 9.15 | ✅ 256 / 8.98 | ✅ 269 / 8.98 | ✅ 196 / 8.73 |
| HiDream-I1 Fast Q3_K_M + Quadruple loader (Llama 3.1 8B Q4_K_M) | ✅ 274 / 10.56 | ✅ 217 / 10.50 | ✅ 293 / 10.55 | ✅ 254 / 8.55 | ✅ 162 / 6.77 |
| SD3.5 Medium Q4_K_M, Triple loader | ✅ 61 / 2.11 | ✅ 60 / 2.09 | ✅ 60 / 2.12 | ✅ 63 / 2.11 | ✅ 53 / 1.84 |
| SD3.5 Large Turbo Q4_0, Triple loader | ✅ 61 / 3.66 | ✅ 35 / 3.66 | ✅ 38 / 3.67 | ✅ 53 / 3.66 | ✅ 28 / 2.41 |
| Chroma1-HD Q4_K_M | ✅ 376 / 13.72 | ✅ 373 / 13.69 | ✅ 376 / 13.74 | ✅ 405 / 14.61 | ✅ 303 / 10.97 |
| FLUX.1 dev Q4_K_S | ✅ 176 / 7.61 | ✅ 169 / 7.62 | ✅ 173 / 7.59 | ✅ 187 / 8.16 | ✅ 131 / 5.72 |
| FLUX.2 klein 4B Q4_0 (sd.cpp) + Qwen3-4B Q8_0 | ✅ 31 / 3.13 | ✅ 32 / 3.12 | ✅ 31 / 3.13 | ✅ 37 / 3.11 | ✅ 24 / 1.87 |
| FLUX.3 klein Q4_0 + Qwen3-VL-4B | ❌ unknown arch | ✅ 81 / 3.82 | ❌ unknown arch | ✅ 90 / 3.79 | ❌ unknown arch |
| Krea 2 Turbo Q4_K_M + Qwen3-VL (also with LoRA) | ❌ `krea2` | ✅ 109 / 11.37 | ❌ no mmproj | ✅ 124 / 11.88 | ✅ 88 / 8.62 |
| Ideogram 4 Q4_0 (sd.cpp, cond + uncond) + Qwen3-VL-8B | ❌ unknown arch | ❌ OOM → ✅ 419 / 19.20 with `--reserve-vram 1` | ❌ no mmproj | ✅ 461 / 18.82 | ✅ 376 / 17.61 |
| Qwen-Image 2.1 Turbo Q4_K_M (Unsloth) | ❌ tensor shape | ⚠️ OOM on the cold run, ✅ 58 / 5.95 on the warm one; ✅ 74 / 6.10 with `--reserve-vram 1` | ❌ no mmproj | ⚠️ as Next | ✅ 58 / 4.31 |
| Qwen-Image 2.1 Q4_0 (sd.cpp), 25 steps | ❌ unknown arch | ❌ OOM → ✅ 176 / 5.99 with `--reserve-vram 1` | ❌ no mmproj | ❌ OOM | ❌ unknown arch |
| Qwen-Image Q3_K_M + Lightning 8 steps, 1328² | ✅ 193 / 17.81 | ✅ 225 / **24.96** | ✅ 195 / 17.76 | ✅ 195 / 16.97 | ✅ 124 / 12.56 |
| HunyuanVideo 1.5 480p Q4_K_M + lightx2v 4 steps, 848×480×61 | ✅ 310 / 36.6 | ✅ 380 / 46.9 | ✅ 386 / 36.5 | ✅ 360 / 36.7 | ✅ 283 / 35.4 |

All models ran **only in Next**. Some need `--reserve-vram 1` ([§8.4](#84-out-of-vram-on-ideogram-4-and-qwen-image-21)), ERNIE needs a one-line fix ([§8.3](#83-next-bug-ministral-3--ernie-image-does-not-load)). molbal comes closest: ERNIE, Neta Lumina and Qwen-Image 2.1 sd.cpp do not work in it. Nif00 fails on 4 models of 16, city96 and leejet on 7.

**Image identity.** On every model that ran in both, Next == city96 == leejet bit for bit. The exception is NewBie, where all packs differ, each even from itself. Rerunning NewBie on a new server (suite 20g) gave a different image both in Next (PSNR 18 dB against 16a) and in city96 (14 dB). So the stock NewBie path itself is nondeterministic, and GGUF has nothing to do with it. molbal matches Next on HiDream, Qwen-Image, SD3.5, FLUX.3 klein, Qwen-Image 2.1 and HV1.5 and differs on Chroma, FLUX dev, FLUX.2 klein and Krea 2 (PSNR 15–30 dB). Nif00 matches nowhere. On HiDream its frame has a different composition (PSNR 8 dB), but the image is meaningful.

**Speed.** Next is level with city96 or faster thanks to the cold load (HiDream 217 vs 274 s, SD3.5 Large 35 vs 61 s). There are two exceptions, both caused by the mmap policy ([§8.10](#810-a-machine-with-8-gb-ram-suite-17c), [§8.14](#814-speed-over-three-rounds-suite-20a)):
- **Qwen-Image 20B Q3_K_M** (9.7 GB) at 1328²: a step takes 25.0 s against 17.8 s, the job 225 against 193 s. The model is larger than 0.8 × free RAM, Next keeps it in mmap, and over 8 steps re-reading from the page cache costs more than city96's one-time copy. The same trade-off as on Flux Q8_0.
- **HunyuanVideo 1.5** (a 4.8 GiB model, but the Qwen2.5-VL 7B text encoder is already in RAM when it loads): Next keeps this model in mmap too — the log has the line "larger than free RAM, keeping it memory-mapped". The steps are 95.6 → 67.5 → 36.6 → 36.6 s: the second step pages the weights in from disk, after that the speed is the same as for everyone (36.6 s). With only 4 steps this shows: a mean of 46.9 vs 36.6 s/step, a job of 380 vs 310 s.

Nif00 is the fastest on warm steps, 1.0–1.7× faster than city96.

**A test bench error and its fix.** In the first HV1.5 run the lightx2v LoRA was put on the `480p_t2v_cfg_distilled` model with shift 7. The frames came out overexposed. According to the lightx2v model card this LoRA was distilled from the plain `480p_t2v`, with 4 steps, CFG 1 and shift 9 recommended. The job was redone with these settings and rerun in every pack. The old run is in `data/runs/16a_models/_old_next__hv15_480p_cfgdistilled_shift7`.

### 8.2 Text encoders on their own (suite 20d)

Pipeline: `CLIPLoader (GGUF)` → `CLIPTextEncode`, the conditioning is saved to disk, two prompts. A cell shows the difference from city96 (from Next if city96 does not load the model).

| Text encoder | Next | leejet | molbal | Nif00 |
|---|---|---|---|---|
| T5-XXL Q8_0, UMT5-XXL Q8_0 | == | == | == | ≠ 5·10⁻⁴…2·10⁻³ |
| Llama 3.1 8B Q4_K_M (HiDream) | == | == | == | == |
| Qwen2.5-VL-7B Q4_K_M | == | == | == | ≠ 1.1·10⁻³ |
| Qwen3-4B Q8_0 | == | == | == | ≠ 2·10⁻⁴ |
| Qwen3-4B UD-IQ2_XXS / UD-IQ1_S | ≠ 4·10⁻⁴ / 1.9·10⁻³ (rounding, [§1.2](#12-why-iq1iq2iq3-differ)) | == | ≠ | ≠ |
| Qwen3-VL-4B / 8B Q4_K_M | ≠ city96 (see below); **molbal == Next** | ❌ no mmproj | == Next | ≠ 1·10⁻³ against Next |
| Gemma 2 2B Q8_0 | ✅ only Next | ❌ | ❌ | ❌ |
| Ministral-3 3B Q8_0 | ❌ `KeyError` → ✅ with the fix | ❌ | ❌ | ❌ |

The numbers are the relative L2 norm of the difference. "==" means bitwise identical tensors.

**city96's Qwen3-VL is wrong.** city96 reads Qwen3-VL as a plain Qwen3. On 4B it returns a 58×2560 tensor: the last layer and, judging by the token count, a different prompt template. Next and molbal return 55×30720, i.e. 12 layers in a row, as Krea 2 / FLUX.3 klein / Ideogram 4 require. That is why Qwen-Image 2.1 fails in city96 with a shape error (`normalized_shape=[4096] … 12288`).

In encoding speed Next is the fastest on IQ files: Qwen3-4B UD-IQ1_S 10.8 s against 43.8 for city96, UD-IQ2_XXS 11.7 against 63.2. On the other text encoders Next is level with city96. Nif00 is the fastest at cold loading (6–10 s), but keeps the text encoder in VRAM: a peak of 3.3–3.8 GB against 0.8–2.3 GB for the others.

### 8.3 Next bug: Ministral-3 / ERNIE-Image does not load

The Next README lists Mistral 3 among the supported text encoders. On ComfyUI 0.42.1 loading fails:

```
comfy/text_encoders/bpe_tokenizer.py, from_tekken_json:  KeyError: 'default_num_special_tokens'
```

**Cause.** `gguf_tekken_tokenizer_loader` in Next's `loader.py` (code inherited from city96) builds the tekken JSON from the GGUF metadata without the field `config.default_num_special_tokens`. Since PR #15503 ("Don't depend on transformers for mistral and llama tokenizers"), ComfyUI parses tekken with its own parser, and this field became mandatory. city96's copy of the code never gets this far, because `mistral3` is rejected earlier. Mistral Small 3.x (`mistral`, the FLUX.2 dev text encoder) takes the same path, so it should fail there too. This was not tested: 24B is too large for this machine.

**Fix.** Two lines, verified on the local branch `bench-tekken-fix` (`c654aa5`) of the bench's clone. Nothing was merged into the Next repository.

```python
    # comfy.text_encoders.bpe_tokenizer.from_tekken_json (ComfyUI #15503) needs this key; GGUF specials are ids 0..N-1
    data["config"]["default_num_special_tokens"] = len(data["special_tokens"])
```

The Ministral-3 GGUF holds exactly 1000 control tokens with ids 0…999, which matches Mistral's tekken format. With the fix (suite 20f) the encoder encodes both prompts, and ERNIE-Image Turbo generates normal images: 94 s cold start, 7.2 s/step.

### 8.4 Out of VRAM on Ideogram 4 and Qwen-Image 2.1

On 4 GB, Next by default fails with a CUDA OOM inside weight dequantization on the first step (`dequantize_blocks_BF16/Q4_K/Q4_0`, a request of 192–936 MiB with 25–47 MiB free). This happens on Ideogram 4, on Qwen-Image 2.1 sd.cpp and on the cold Qwen-Image 2.1 Turbo; the warm one passes. molbal and Nif00 **do not fail** on Ideogram 4 and Qwen-Image 2.1 Turbo. ComfyUI loads so many quantized weights into VRAM that there is no room left for the temporary fp16 tensor of the largest layer. With `--reserve-vram 1` all three models pass in Next (suite 20f). The README should recommend `--reserve-vram` on 4 GB. Better still, the loader should reserve memory for dequantizing the largest layer by itself.

### 8.5 Ultra-low quants: TQ1_0, TQ2_0, IQ2_XS, IQ2_XXS, IQ1_S (suite 16b)

These are synthetic Anima turbo v1.1 UNets built with `llama-quantize` (llama.cpp b3962, city96 branch) with a uniform imatrix. Every layer is quantized, so **the images are noise in every pack**: on a 2B model such quants are useless without a real imatrix and without protecting the sensitive layers. The suite tests only dequantization: speed and identity between packs.

| Quant | city96 | **Next** | leejet | rebel | chriscole | calcuis | molbal | Nif00 |
|---|---|---|---|---|---|---|---|---|
| TQ1_0, s/step | 13.8 | **1.88** | 14.2–16.6 | 21.7–31.2 | 15.2–21.1 | 1.64 | 15.6 | 11.3–20.1 |
| TQ2_0 | 10.4–11.1 | **1.59** | 13.5–31.5 | 19.9–34.4 | 13.3 | 1.58 | 15.5–16.2 | 14.7–18.9 |
| IQ2_XS | 32.9 | **2.53** | 31.0–33.3 | 31.7–33.4 | 31.3–32.6 | 3.01 | 2.74 | 1.58–1.62 |
| IQ2_XXS | 30.7 | **2.51** | 32.6–43.3 | 31.5–33.8 | 2.55 | 3.08 | 2.80 | 1.67 |
| IQ1_S | 20.7–22.3 | **2.16** | 22.5–29.0 | 21.5–24.9 | 2.30 | 2.32 | 25.0–26.4 | 1.64 |
| Identity with city96 | — | TQ == ; IQ ≠ (PSNR 19–39) | all == | all == | IQ1_S ≠, the rest == | TQ ≠ (PSNR 16), IQ == | ≠ | ≠ |
| Black image (NaN) | | | | | | | TQ1_0, TQ2_0, IQ2_XS A3 | the same |

- **Next** dequantizes TQ and IQ on the GPU 6.5–13× faster than city96; the full job time is 14–22 s against 86–268. Next's TQ1_0 and TQ2_0 are bit-for-bit identical to city96. IQ differs only in rounding ([§1.2](#12-why-iq1iq2iq3-differ)); on a noise image this gives PSNR 19–39 dB.
- **molbal and Nif00** give a **black image** on TQ1_0, TQ2_0 and one IQ2_XS, i.e. NaN/Inf appear in their dequantization path. city96 and Next produce finite noise on the same files. This is a bug of those forks.
- **calcuis** gives a TQ image different from every other pack (PSNR 16 dB against city96): it seems to have a different TQ implementation.

### 8.6 Advanced loader options: `patch_on_device` and `patch_dtype` (suite 16b)

Anima base Q8_0 + turbo LoRA, `patch_on_device` = 0/1 × `patch_dtype` = default/float16/bfloat16/float32. In all 8 combinations Next is bit-for-bit identical to city96 and the speed is the same: 1.65–1.80 s/step, bfloat16 the fastest, float32 and default the slowest.

### 8.7 `gguf` versions (suite 16c and pytest)

city96 and Next were run with `gguf` 0.17.1, 0.19.0 (default) and master (llama.cpp `ed2153e` from 2026-11-26, package version also 0.19.0), swapped through `PYTHONPATH`. Jobs: Anima Q4_K_M/IQ2_XS/IQ3_XXS/TQ1_0, Flux Q4_K_S, Z-Image text encoders UD-IQ1_S/UD-IQ2_M.
- **Images:** 14/14 bit for bit with 0.19.0 in both packs on both alternative versions.
- **Speed:** for Next it does not depend on the version (IQ2_XS 2.5–2.6, TQ1_0 1.9 s/step). For city96, which dequantizes through numpy from `gguf`, TQ1_0 is slower on newer versions: 11.4 → 14.1 → 14.5 s/step.
- **Next's pytest.** On gguf 0.17.1, 22/22 pass. On master, **21/22**: `test_compile_path` fails because master added the type F8_E4M3 (43), and Triton cannot do `fp8e4nv` on Ampere (sm_86). Because of that `compile_dequant` marks the compilation as failed. Eager F8_E4M3 dequantization itself matches gguf-py bit for bit. The README claims "22 cases… gguf 0.13.0, 0.17.1, 0.19.0 and master — all pass"; on RTX 30xx this is wrong for master. Either skip the fp8 types in `test_compile_path` on sm < 89, or do not compile them.

### 8.8 Wan 2.2 T2V A14B: two models larger than RAM (suite 17a)

The official `video_wan2_2_14B_t2v` template: high and low noise A14B Q3_K_M (7.2 GB each, 14.3 GB together, with 9.5 GB of free RAM), the lightx2v 4-step LoRA, UMT5 Q8_0. The Q4_K_M files did not fit on the disk, so Q3_K_M was used.

- **640×640×81 (as in the template)** fails with a CUDA OOM in **every** pack. A single FFN activation takes 886 MiB; this is the 4 GB limit and has nothing to do with GGUF.
- **640×640×33:**

| | city96 | Next | Next `RELEASE_MMAP=1` | molbal | Nif00 |
|---|---|---|---|---|---|
| Full time, s | 299 | **257** | 276 | 307 | 210 |
| Step, s | 43.7 | 46.1 | 44.0 | 43.7 | 40.5 |
| swap-in, pages | 611 k | **54 k** | 100 k | 222 k | 57 k |
| Identity | — | == | == | == | ≠ |

Next is 14% faster than city96 and barely touches swap. Video: `data/videos/16_20/wan22_14b_*.mp4`.

### 8.9 Switching models in one server (suite 17b)

A sequence of 6 jobs in one process: Flux Q8_0 → Z-Image Q8_0 → FLUX dev Q4_K_S → Flux Q8_0 → Z-Image Q8_0 → Flux Q8_0. The total size of the models is well above the RAM.

| Job | city96 | **Next** | Next `RELEASE_MMAP=1` | Nif00 |
|---|---|---|---|---|
| 1. Flux Q8_0 (cold) | 126 | **73** | 78 | 45 |
| 2. Z-Image Q8_0 | 61 | 61 | 60 | 53 |
| 3. FLUX dev Q4_K_S | 177 | 177 | 173 | 131 |
| 4. Flux Q8_0 (again) | 127 | **56** | 124 | 34 |
| 5. Z-Image Q8_0 (again) | 79 | **61** | 81 | 53 |
| 6. Flux Q8_0 (third time) | 137 | **67** | 144 | 41 |
| **Total, s** | **707** | **495** | **661** | **358** |
| Peak swap, GB | 18.7 | **7.1** | 18.0 | 2.2 |

Next is 30% faster than city96: when it comes back to Flux, it does not copy 12.7 GB again and does not churn swap. All 6 images of city96, Next and Next `RELEASE_MMAP=1` are bit-for-bit identical; Nif00's are not.

### 8.10 A machine with 8 GB RAM (suite 17c)

The memory limit is set with a cgroup: `systemd-run --user --scope -p MemoryMax=8G`, and the no-swap variant adds `-p MemorySwapMax=0`. Jobs: Z-Image Q8_0 (7.2 GB) and Flux Q8_0 (12.7 GB) + T5 Q8_0 (5 GB). Full time, s:

| | city96 | **Next** | Next `RELEASE_MMAP=1` |
|---|---|---|---|
| Z-Image, 8 GB + swap | 77 / 61 | 83 / 59 | 73 / 62 |
| Flux, 8 GB + swap | 609 / 615 (step 107–122 s) | **303 / 371** (step 71–76 s) | 642 / 628 |
| Z-Image, 8 GB without swap | 59 / 57 | 58 / 57 | 58 / 57 |
| Flux, 8 GB without swap | ❌ **killed by the OOM killer** | ✅ **65 / 63** (step 11.8 s) | ❌ **killed by the OOM killer** |

This is the strongest argument for Next's mmap policy. On 8 GB without swap, Flux Q8_0 works only in Next: the kernel can drop and re-read mmap pages, but not copied weights. With swap Next is twice as fast as city96. Wherever a job finished, the images are bit-for-bit identical (6/6).

### 8.11 The HDD fix: checking `fast_storage` (suites 17d/17e)

The proposal of [§7.3](#73-what-to-fix-in-next) is implemented on the local branch `bench-fast-storage` (`46811d6`, +17/−2 lines in `nodes.py`, not merged into the Next repository):
- `storage_is_slow(path)` returns `comfy.storage.fast_storage(path) is False`;
- `release_mmap_policy` copies the weights if the disk is slow;
- `UnetLoaderGGUF` stores the file path in the patcher, and `clone()` carries it over.

The loader tests from the repository pass 12/12. In the bench the pack is called `next_fs`. Time in seconds; the first number is the cold run, the second the warm one, two rounds:

| Model from the HDD | city96 | Next (before) | Next `RELEASE_MMAP=1` | **Next + fix** |
|---|---|---|---|---|
| Z-Image Q8_0 | 170 / 50 | 170 / 52 | 172 / 51 | **171 / 53** |
| FLUX schnell Q8_0 | 294 / 404 | 598 / 560 | 297 / 401 | **291 / 418** (r1: 295 / 407) |
| MiniMax H3 Q4_K, 8 steps | 331 (leejet) | 1066 | 422 | **330** |
| LTX-2.5 Q4_K_M, full time (the decode ran out of memory after sampling) | 785 | 1719 | 894 | **885** |

- The fix removes the regression completely: on the HDD Next is level with city96 (a Flux step takes 7.5 s instead of 138).
- On NVMe the behaviour does not change: btrfs, `fast_storage` = None. Control `next_fs__flux_nvme`: 69 s cold.
- The images with the fix are bit-for-bit identical to the previous Next (12/12), and so is the MiniMax latent.
- LTX on the HDD, as in suite 15b for every pack, runs out of memory in the tiled decode after sampling. The sampling time is now level with the `RELEASE_MMAP=1` variant.

### 8.12 LoRA (suite 18a)

| Job | Identity | Full time, s (city96 / Next / leejet / molbal / Nif00) |
|---|---|---|
| Flux schnell Q8_0 without LoRA / XLabs realism / realism + add-details | city96 == Next == leejet | 103 / 78 / 96 / 98 / 46; 159 / 46 / 141 / 139 / 28; 189 / 55 / 162 / 143 / 40 |
| Flux schnell Q4_K_S, the same | == | 132 / 39 / 134 / 128 / 28; 67 / 33 / 63 / 35 / 25; 85 / 41 / 91 / 40 / 29 |
| FLUX dev Q4_K_S + add-details | == | 251 / 251 / 222 / 254 / 154 |
| Z-Image Q8_0 / Q4_K_M without LoRA, pixel, pixel + painting | == | 54–60 for all, Nif00 47–55; 48–58, Nif00 40–45 |

- **Quality.** All 13 jobs of city96, Next and leejet are bit-for-bit identical. molbal and Nif00 differ (PSNR 22–26 dB).
- **Speed.** Next's warm step with LoRA on Flux Q8_0 is slower (10.7–12.5 s against 7.7–10.1 for city96): the model is in mmap, plus the LoRA patch on every step. Next's full time is still 1.3–3.4× shorter. On Z-Image and Q4 files there is no difference.

### 8.13 Full MiniMax H3 template in other packs (suite 18b)

The same run as in [§6.2](#62-full-minimax-h3-template-with-turbo-lora-suite-14) (864×480×124, turbo LoRA):
- molbal — 986 s (94 s/step);
- Next with `GGUF_RELEASE_MMAP=1` — 922 s (87 s/step);
- Next by default (suite 14) — 783 s.

The full template runs on 4 GB in molbal too; Next is 21% faster. city96 and Nif00 do not load MiniMax. molbal's video: `data/videos/16_20/minimax_h3_full_template__molbal.mp4`.

### 8.14 Speed over three rounds (suite 20a)

city96 and Next, 3 rounds each with alternating packs. Full job time, mean ± standard deviation, s:

| Job | city96 | Next | Step, s (city96 / Next) |
|---|---|---|---|
| Flux schnell Q8_0 (12.7 GB, cold) | 101.3 ± 17.8 | **71.0 ± 1.5** | 7.60 / 13.83 |
| Flux schnell Q4_K_S | 52.3 ± 1.4 | 51.2 ± 3.4 | 7.52 / 7.61 |
| Z-Image Q8_0 | 57.5 ± 0.5 | 56.7 ± 0.1 | 5.29 / 5.28 |
| Z-Image Q4_K_M (warm) | 48.1 ± 0.1 | 48.0 ± 0.1 | 5.37 / 5.36 |
| Wan 2.2 5B Q4_K_M, 832×480×33 | 227.0 ± 4.6 | 222.3 ± 5.1 | 6.32 / 6.31 |

This confirms [§3](#3-speed). When the model fits in RAM, the packs are level and the difference is below the spread. On Flux Q8_0 Next is 30% faster and more stable, although its warm step is 80% slower (13.8 vs 7.6 s). In all 15 pairs the images are bit-for-bit identical.

### 8.15 FLUX quant quality vs bf16 (suite 20b)

The reference is `flux1-schnell` bf16 (23.8 GB, stock loader, read from the HDD, 28 min per image), 3 prompts, 1024², 4 steps, T5 Q8_0. The GGUF runs of suite 05 were compared against it:

| Quant | PSNR, dB | LPIPS |
|---|---|---|
| Q8_0 | 23.8–28.7 | 0.034–0.056 |
| Q4_K_S | 15.3–18.5 | 0.17–0.34 |
| Q2_K | 11.9–15.4 | 0.45–0.63 |

city96 and Next give identical numbers to the last digit, because their images are bit-for-bit identical. leejet, molbal and Nif00 on Q4_K_S/Q2_K: PSNR 11.8–18.5 dB, the same level.

### 8.16 Nif00 determinism (suite 20c)

Three repeats in one server (Flux Q4_K_S, Anima Q4_K_M):
- Nif00 gives three identical images both by default and with `--disable-dynamic-vram`. The Flux Q4_K_S image from 20c also matches the run in another server (18a), so Nif00 is deterministic **as long as the model fits in memory**.
- The nondeterminism of [§7](#7-models-on-a-slow-disk-suites-15a15b15c) (FLUX Q8_0, LTX: PSNR 22–31 dB between runs) appears under memory pressure. Apparently Nif00's DynamicVRAM lays out the computation differently depending on free RAM/VRAM.
- With `--disable-dynamic-vram`, Nif00's Anima is bit-for-bit identical to city96, Flux is not (27.7 dB).

### 8.17 CPU (suite 20e)

`--cpu`, Anima turbo 512², 8 steps, warm step, s:

| Quant | city96 | Next | leejet |
|---|---|---|---|
| Q8_0 | 10.34 | 10.33 | 10.12 |
| Q4_K_M | 11.33 | 11.25 | 11.20 |
| IQ3_XXS (synthetic) | 37.41 | **14.10** | 39.99 |
| bf16, stock loader | 8.44 | | |

On CPU Next is level with city96 on K-quants. On IQ it is 2.6× faster, because it dequantizes through torch rather than numpy. Q8_0 and Q4_K_M are bit-for-bit identical, IQ3_XXS differs by rounding (PSNR 43 dB).

### 8.18 LTX-2.5 in full, two stages (suite 16d)

The official `video_ltx2_5_t2v`: stage 1 at 640×352 → ×2 latent upsampler → stage 2 at 1280×704, 97 frames, tiled decode of video and audio. The conditioning is Gemma 4 from Next (07a), so city96 can run the transformer too.

| | city96 | **Next** |
|---|---|---|
| Full time, s | 960 | **339** |
| Step, s | 46.4 | **15.2** |
| swap-in, pages | 9.7 M | **0.16 M** |
| Latents | bit for bit | bit for bit |

- With the template's tiles (512/64/64/16) both packs run out of memory in the 1280×704 decode after sampling. The job was rerun with tiles 256/32/32/8.
- Next is **2.8×** faster. This confirms the README claim about full two-stage LTX on 4 GB; there it takes 25 minutes together with the text encoder on CPU.
- Video with audio: `data/videos/16_20/ltx25_full_1280x704x97__city96_next_identical.mp4`.

### 8.19 What could not be tested

- **Windows, AMD/ROCm, a card with more VRAM, SATA SSD.** No such hardware. `MyFiles` is a 5400 rpm USB HDD, not an SSD.
- **Swap on a slow disk.** Needs `sudo`.
- **Mistral Small 3.x 24B (FLUX.2 dev).** Does not fit. The bug of [§8.3](#83-next-bug-ministral-3--ernie-image-does-not-load) most likely affects it too.
- **Wan 2.2 14B, Qwen-Image, HiDream** were tested as Q3_K_M instead of Q4_K_M: the Q4_K_M files did not fit on the disk. Wan 14B ran 33 frames instead of 81 ([§8.8](#88-wan-22-t2v-a14b-two-models-larger-than-ram-suite-17a)).
- **The templates' prompt enhancers** were not used; the prompts were fed as they are.
- **Synthetic TQ/IQ quants** test only dequantization; their images are noise ([§8.5](#85-ultra-low-quants-tq1_0-tq2_0-iq2_xs-iq2_xxs-iq1_s-suite-16b)).
