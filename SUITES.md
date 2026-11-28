# Suite catalogue

**English** · [Русский](ru/SUITES.md)

[← Back to contents](README.md)

A suite is a set of jobs stored as data (`harness/suites/<id>.json`). Rerunning it reproduces the same workflows, seeds and order. The environment is E1 (ComfyUI 0.42.1, torch 2.12.1) unless stated otherwise. For what the pack names mean, see the [methodology](METHODOLOGY.md#packs-what-was-compared).

"Jobs" is the number of jobs in the final runs, without archived ones. "OK" means status `ok`. Jobs with an error status are expected failures of the packs (unknown architecture, OOM etc.), discussed in the results. The exception is 07b/07c: there the latents were saved before the final VAE decode, and the decode itself runs out of memory on 4 GB in every pack, so the status is error even though the result is complete. "GPU time" is the sum of the full job times.

## First round: quality and speed (25–26 November)

| Suite | What it tests | Models and parameters | Packs | Jobs / OK | GPU time | Results |
|---|---|---|---|---|---|---|
| 00_smoke | the bench works | Anima Q4_K_M | city96, next, stock | 6 / 6 | 0.03 h | — |
| 01_anima_quality | quality of every quant, identity between packs | Anima turbo v1.1: 7 quants Q8_0…Q3_K_M × 5 prompts × 2 seeds, 1024²; resolutions 512², 832×1216, 1344×768, 1536²; 8 steps euler/simple, cfg 1 | all 13 | 406 / 370 | 1.69 h | [§1](RESULTS.md#1-quality-next-vs-city96), [§2](RESULTS.md#2-quant-quality-vs-the-original-same-for-city96-and-next) |
| 02_anima_speed | step speed, 3 ABAB rounds | Anima Q8_0/Q4_K_M/Q3_K_M, 512² and 1024² | city96, next, leejet, molbal, molbal_nokq, nif00, blepping_* | 351 / 312 | 1.11 h | [§3.1](RESULTS.md#31-anima-3-interleaved-rounds-warm-step-sstep) |
| 03_anima_options | options and unusual files | Q2_K, BF16-GGUF, `dequant_dtype` (5 variants), turbo LoRA, Anima base 30 steps cfg 4, Qwen3-0.6B encoders Q8_0/Q4_K_M/IQ4_XS, IQ4_XS/IQ4_NL/IQ3_M/IQ3_XXS synth. | 11 packs | 272 / 260 | 3.46 h | [§1](RESULTS.md#1-quality-next-vs-city96), [§3.4](RESULTS.md#34-iq-quants-in-full-generation-anima-10241024-sstep) |
| 04_zimage | Z-Image Turbo: quants and text encoders | 6 quants Q8_0…Q2_K × 4 prompts, 3 resolutions; Qwen3-4B encoders from Q8_0 down to UD-IQ1_S; 8 steps res_multistep, shift 3 | 11 packs | 313 / 245 | 4.82 h | [§1](RESULTS.md#1-quality-next-vs-city96), [§2](RESULTS.md#2-quant-quality-vs-the-original-same-for-city96-and-next) |
| 05_flux | FLUX.1 schnell, a model close to the RAM size | Q2_K/Q4_K_S/Q8_0 × 3 prompts, T5 Q8_0/Q4_K_M, 1024², 4 steps | 7 packs | 62 / 41 | 0.84 h | [§3.2](RESULTS.md#32-other-models-warm-sstep-full-job-time) |
| 06_wan5b | Wan 2.2 TI2V 5B, video | Q8_0/Q4_K_M/Q3_K_S + fp16, 832×480×33, 20 steps uni_pc, cfg 5, UMT5 GGUF | 7 packs | 15 / 12 | 0.71 h | [§3.2](RESULTS.md#32-other-models-warm-sstep-full-job-time) |
| 07a_ltx_encode | the Gemma 4 12B text encoder | gemma4-12b Q5_K_M | city96, next, leejet, molbal, nif00 | 5 / 2 | 0.11 h | [§6](RESULTS.md#6-forks-compatibility-and-problems-found) |
| 07b_ltx_stage1 | LTX-2.5 22B, larger than RAM, 2 rounds | LTX-2.5 Distilled Q4_K_M, 640×352×97 + audio, 8 steps of stage 1 | city96, next | 4 / 0* | 0.37 h | [§3.3](RESULTS.md#33-ltx-25-22b-q4_k_m-157-gb-file-15-gb-ram-640352-97-frames-8-steps-of-stage-1) |
| 07c_ltx_stage1_forks | the same for the forks, and the mmap control | the same | leejet, molbal, nif00, next_relmmap | 4 / 0* | 0.49 h | [§3.3](RESULTS.md#33-ltx-25-22b-q4_k_m-157-gb-file-15-gb-ram-640352-97-frames-8-steps-of-stage-1) |
| 08_env_E2 | older environment | **E2**: torch 2.9.1, gguf 0.13.0; Anima, IQ synth., Z-Image text encoders | 6 packs | 81 / 64 | 0.68 h | [§1.1](RESULTS.md#11-bit-exact-match-per-suite) |
| 09_flags | ComfyUI launch flags | default, `--disable-dynamic-vram`, `--lowvram`, `--novram`, `--fast-disk`, the Next author's working flags | city96, next, molbal, nif00 | 120 / 120 | 1.07 h | [§3.5](RESULTS.md#35-launch-flags-anima-q4_k_m-10241024-warm-sstep) |
| 10_comfy046 | new ComfyUI version | **E3**: ComfyUI 0.46.0; Anima, Z-Image, text encoders | 9 packs | 119 / 98 | 0.78 h | [§1.1](RESULTS.md#11-bit-exact-match-per-suite) |
| 11_determinism | repeatability | 3 jobs × 3 repeats, including Z-Image Q8_0 Z4 | city96, next | 18 / 18 | 0.25 h | [§1.3](RESULTS.md#13-the-single-z-image-q8_0-z4-mismatch) |
| 12a_qwen25vl_encode | the Qwen-Image text encoder | Qwen2.5-VL-7B Q4_K_M + mmproj, 2 prompts | 8 packs | 16 / 16 | 0.05 h | [§6.1](RESULTS.md#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d) |
| 12b_minimax_encode | the MiniMax H3 text encoder | Qwen3-VL-32B UD-Q2_K_XL, default and `--novram` | 7 packs | 14 / 6 | 0.16 h | [§6.1](RESULTS.md#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d) |
| 12c_minimax_sample | MiniMax H3, sampling | pruned Q4_K (sd.cpp), 608×352×22, 8 steps res_multistep | 7 packs | 8 / 6 | 0.14 h | [§6.1](RESULTS.md#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d) |
| 12d_minimax_encode_long | the template's long prompt | Qwen3-VL-32B, 388 tokens | molbal, next, nif00 | 3 / 3 | 0.03 h | [§6.1](RESULTS.md#61-the-other-rows-of-the-readme-compatibility-table-suites-12a12d) |
| 13_decode | video from saved latents | VAE decode of LTX and MiniMax, tiles 256/32 | next | 3 / 3 | 0.01 h | [§3.3](RESULTS.md#33-ltx-25-22b-q4_k_m-157-gb-file-15-gb-ram-640352-97-frames-8-steps-of-stage-1) |
| 14_minimax_full | the full `video_minimax_h3_t2v` template | 864×480×124, turbo LoRA, 8 steps, audio | next | 1 / 1 | 0.22 h | [§6.2](RESULTS.md#62-full-minimax-h3-template-with-turbo-lora-suite-14) |

\* see the note above the table.

## Slow disk (27 November)

| Suite | What it tests | Models and parameters | Packs | Jobs / OK | GPU time | Results |
|---|---|---|---|---|---|---|
| 15a_hdd_image | images from the HDD, cold and warm start, 2 rounds | Z-Image Q8_0 (fits in RAM), FLUX schnell Q8_0 (larger than 0.8 × free RAM) | city96, next, next_relmmap, nif00 | 32 / 32 | 2.35 h | [§7](RESULTS.md#7-models-on-a-slow-disk-suites-15a15b15c) |
| 15b_hdd_video | video from the HDD | LTX-2.5 Q4_K_M, MiniMax H3 Q4_K | city96, leejet, molbal, next, next_relmmap, nif00 | 8 / 4 | 1.80 h | [§7](RESULTS.md#7-models-on-a-slow-disk-suites-15a15b15c) |
| 15c_nvme_image | NVMe control for 15a | the same as 15a | the same | 32 / 32 | 0.70 h | [§7](RESULTS.md#7-models-on-a-slow-disk-suites-15a15b15c) |

## Second round: filling the gaps (27–28 November)

| Suite | What it tests | Models and parameters | Packs | Jobs / OK | GPU time | Results |
|---|---|---|---|---|---|---|
| 16a_models | 16 new models from official templates | see [MODELS](MODELS.md#suite-16a-16-models-from-official-templates) | city96, next, leejet, molbal, nif00 | 120 / 82 | 3.46 h | [§8.1](RESULTS.md#81-new-models-from-official-templates-suite-16a) |
| 16b_quants_opts | TQ1_0/TQ2_0/IQ2_XS/IQ2_XXS/IQ1_S synth.; `patch_on_device` × `patch_dtype` | Anima turbo / base + LoRA | 8 packs | 96 / 96 | 2.72 h | [§8.5](RESULTS.md#85-ultra-low-quants-tq1_0-tq2_0-iq2_xs-iq2_xxs-iq1_s-suite-16b), [§8.6](RESULTS.md#86-advanced-loader-options-patch_on_device-and-patch_dtype-suite-16b) |
| 16c_gguf_versions | `gguf` 0.17.1 / 0.19.0 / master | Anima Q4_K_M/IQ2_XS/IQ3_XXS/TQ1_0, Flux Q4_K_S, encoders UD-IQ1_S/UD-IQ2_M | city96, next | 42 / 42 | 1.09 h | [§8.7](RESULTS.md#87-gguf-versions-suite-16c-and-pytest) |
| 16d_ltx_full | LTX-2.5 in full, two stages | 640×352 → ×2 upsampler → 1280×704, 97 frames + audio | city96, next | 4 / 2 | 0.87 h | [§8.18](RESULTS.md#818-ltx-25-in-full-two-stages-suite-16d) |
| 17a_wan14b | two models larger than RAM | Wan 2.2 T2V A14B high + low Q3_K_M, lightx2v 4-step LoRA, 640×640×81 and ×33 | city96, next, next_relmmap, molbal, nif00 | 10 / 5 | 0.45 h | [§8.8](RESULTS.md#88-wan-22-t2v-a14b-two-models-larger-than-ram-suite-17a) |
| 17b_switch | 6 model switches in one server | Flux Q8_0 → Z-Image Q8_0 → FLUX dev Q4_K_S → Flux → Z-Image → Flux | city96, next, next_relmmap, nif00 | 24 / 24 | 0.62 h | [§8.9](RESULTS.md#89-switching-models-in-one-server-suite-17b) |
| 17c_small_ram | a machine with 8 GB RAM (cgroup) | Z-Image Q8_0, Flux Q8_0 + T5 Q8_0; with and without swap | city96, next, next_relmmap | 24 / 20 | 1.14 h | [§8.10](RESULTS.md#810-a-machine-with-8-gb-ram-suite-17c) |
| 17d_hdd_fs_image | the HDD fix, images | as 15a | next_fs | 12 / 12 | 0.61 h | [§8.11](RESULTS.md#811-the-hdd-fix-checking-fast_storage-suites-17d17e) |
| 17e_hdd_fs_video | the HDD fix, video | as 15b | next_fs | 2 / 1 | 0.34 h | [§8.11](RESULTS.md#811-the-hdd-fix-checking-fast_storage-suites-17d17e) |
| 18a_lora | LoRA through the stock loaders | Flux schnell Q8_0/Q4_K_S, FLUX dev Q4_K_S, Z-Image Q8_0/Q4_K_M; 0–2 LoRAs | city96, next, leejet, molbal, nif00 | 65 / 65 | 1.45 h | [§8.12](RESULTS.md#812-lora-suite-18a) |
| 18b_minimax_full_forks | the full MiniMax template in other packs | as 14 | molbal, next_relmmap | 2 / 2 | 0.53 h | [§8.13](RESULTS.md#813-full-minimax-h3-template-in-other-packs-suite-18b) |
| 20a_speed_rounds | speed, 3 ABAB rounds | Flux Q8_0/Q4_K_S, Z-Image Q8_0/Q4_K_M, Wan 5B Q4_K_M | city96, next | 30 / 30 | 0.78 h | [§8.14](RESULTS.md#814-speed-over-three-rounds-suite-20a) |
| 20b_flux_ref | bf16 reference for FLUX | flux1-schnell bf16 (23.8 GB, from the HDD), 3 prompts | stock (through the next server) | 3 / 3 | 1.39 h | [§8.15](RESULTS.md#815-flux-quant-quality-vs-bf16-suite-20b) |
| 20c_nif00_determinism | Nif00 determinism | Flux Q4_K_S, Anima Q4_K_M × 3 repeats; default and `--disable-dynamic-vram` | city96, nif00 | 18 / 18 | 0.19 h | [§8.16](RESULTS.md#816-nif00-determinism-suite-20c) |
| 20d_encoders | 11 text-encoder files on their own, 2 prompts | see [MODELS](MODELS.md#text-encoders) | city96, next, leejet, molbal, nif00 | 110 / 88 | 0.39 h | [§8.2](RESULTS.md#82-text-encoders-on-their-own-suite-20d) |
| 20e_cpu | `--cpu` | Anima Q8_0/Q4_K_M/IQ3_XXS synth./bf16, 512² | city96, next, leejet, stock | 10 / 10 | 0.39 h | [§8.17](RESULTS.md#817-cpu-suite-20e) |
| 20f_tekken_fix | checking the two fixes | ERNIE + Ministral-3 (next_tk); Ideogram 4, Qwen-Image 2.1 ×2 with `--reserve-vram 1` | next_tk, next_rv, city96_rv | 12 / 8 | 0.27 h | [§8.3](RESULTS.md#83-next-bug-ministral-3--ernie-image-does-not-load), [§8.4](RESULTS.md#84-out-of-vram-on-ideogram-4-and-qwen-image-21) |
| 20g_newbie_det | NewBie determinism | NewBie Exp0.1, 2 repeats | city96, next | 4 / 4 | 0.12 h | [§8.1](RESULTS.md#81-new-models-from-official-templates-suite-16a) |

## Totals

| | |
|---|---|
| Suites | 41 |
| Jobs (without archived) | **2481**, of which 2163 successful |
| Total full job time | **38.7 h** |
| "Next vs city96" pairs checked for bitwise identity | 286 in the first round (268 identical; without IQ1–IQ3 — 268/269) + 110 in the second (without IQ1–IQ3 and NewBie — 91/91); recomputed by `verify/verify_claims.py` |
