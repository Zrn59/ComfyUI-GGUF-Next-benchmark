# Checking the claims of the Next README

**English** · [Русский](ru/CLAIMS.md)

[← Back to contents](README.md)

Every claim of the Next README (at commit `29360ec`) against what the test bench measured. ✅ — confirmed, ⚠️ — confirmed with caveats, ❌ — not confirmed. Links go to the details in [RESULTS.md](RESULTS.md); fixes and suggestions are collected in [ISSUES.md](ISSUES.md).

| Claim | Result |
|---|---|
| Bit-for-bit the same result as upstream (Anima, with and without LoRA) | ✅ Confirmed more broadly: 268/269 jobs on 5 architectures, 2 torch versions, 2 ComfyUI versions, 6 sets of launch flags. ⚠️ Not true for IQ1/IQ2/IQ3 files (Unsloth UD): the image differs at rounding level; the README should say so. |
| IQ1/IQ2/IQ3 in torch, bit-for-bit with gguf-py | ✅ Bit-for-bit in fp32 (microbenchmark + pytest). In fp16/bf16, with the usual rounding of torch kernels. |
| Anima Q4_K_M step, 64×64 latent: 639 ms instead of 724 (−12%) | ✅ In this test 617 vs 683 ms (−10%). |
| Peak VRAM is not higher | ✅ |
| Q4_K 4.5/4.5/0.8 ms, Q6_K 6.3/6.3/2.8, IQ3_XXS 735 → 11.6 ms | ✅ In this test Q4_K 4.4/3.9/1.1, Q6_K 5.9/5.2/2.1, IQ3_XXS 888 → 10.5 ms. |
| LTX-2.5: "a step takes 547–580 s with upstream… 114–129 s with GGUF-Next" | ⚠️ The mechanism is confirmed (control run with `GGUF_RELEASE_MMAP=1`), but: (1) this is the time of the whole 8-step sampling, not of one step, so the README wording is wrong; (2) in this test city96 takes 435–482 s and Next 129–229 s, a 2–3.7× speedup rather than 4.2–5×. |
| A model larger than free RAM stays in mmap; `GGUF_RELEASE_MMAP=1` copies it | ✅ Regular RAM 5.2 vs 10.6 GB, swap 0.3 vs 22–30 GB. The downside (mentioned in the README): on Flux Q8_0 a step is 1.4–2.8× slower, but the full time is shorter. ❌ **This holds only for a fast disk.** From an HDD the same mechanism makes Next 2–3× slower than city96 on Flux, LTX and MiniMax, see [§7](RESULTS.md#7-models-on-a-slow-disk-suites-15a15b15c). The README needs a caveat, or better, a disk-type check. |
| `compile_dequant` changes small details, like TorchCompileModel | ✅ Details change (1 of 2 seeds). The kernels are 4–10× faster, but there is no gain in Anima generation. |
| molbal differs from city96, and not because of its Triton backend | ✅ Confirmed on 89 jobs; the same with the backend turned off. The source is the DynamicVRAM/QuantizedTensor path (as in Nif00). |
| ChrisColeTech is bit-for-bit with city96 on Anima; needs OpenCV | ✅ Plus new problems: torchaudio and unsatisfiable requirements. |
| Gemma 4: city96/leejet reject it, Nif00 KeyError, molbal and Next work | ✅ Matches (ChrisColeTech was not tested on Gemma 4). |
| LTX-2.5 Q4_K_M loads in all 6 packs | ✅ city96, Next, leejet, molbal, Nif00 — stage 1 runs. |
| MiniMax H3 Q4_K: city96 and Nif00 ❌ unknown architecture, the rest ✅ | ✅ Confirmed. All working packs give the same latent bit for bit. |
| Qwen2.5-VL-7B: encoding bit-for-bit in city96, leejet, molbal, Next; ChrisColeTech — CUDA OOM | ✅ Bit-for-bit confirmed (also in calcuis and RealRebelAI). ❌ ChrisColeTech ran without OOM in this test (peak 3.3 GB). |
| Qwen3-VL-32B: city96 TypeError, leejet wrong keys, ChrisColeTech wrong sizes — confirmed. Nif00 and molbal — CUDA OOM; "only GGUF-Next runs the Qwen3-VL-32B encoder of MiniMax H3 on 4 GB" | ❌ Not reproduced: molbal and Nif00 encode on 4 GB both in the default mode and with the template's long prompt. Next is the fastest (20 s vs 50 and 101) and the most frugal with VRAM (1.8 GB) and RAM. |
| 22 pytest cases pass on gguf 0.13 and 0.19, CPU and CUDA, with compilation | ✅ 22/22 on both. |
| …and on gguf 0.17.1 and master | ✅ 0.17.1: 22/22. ❌ master: 21/22 on an RTX 3050 — `test_compile_path` fails on F8_E4M3 (Triton has no fp8e4nv on sm_86), see [§8.7](RESULTS.md#87-gguf-versions-suite-16c-and-pytest). Images with master are bit-for-bit the same as with 0.19.0. |
| Text encoders: + Gemma 2, Qwen2, Mistral 3, Qwen3-VL | ✅ Gemma 2 (Neta Lumina) — only Next. ✅ Qwen3-VL 4B/8B (Krea 2, FLUX.3 klein, Ideogram 4, Qwen-Image 2.1); molbal gives the same tensor bit for bit. ❌ **Mistral 3 (Ministral-3 3B, ERNIE-Image) does not load** on ComfyUI 0.42.1: `KeyError: 'default_num_special_tokens'`, fix in [§8.3](RESULTS.md#83-next-bug-ministral-3--ernie-image-does-not-load). Qwen2 was not tested. |
| Llama, Gemma 3 | ✅ Llama 3.1 8B (HiDream): bit-for-bit in all 5 packs. ✅ Gemma 3 4B (NewBie) works; comparing packs is prevented by NewBie's own nondeterminism. |
| Dual/Triple/QuadrupleCLIPLoader (GGUF) | ✅ Triple (SD3.5 Medium/Large), Quadruple (HiDream), Dual (HV1.5, Flux, NewBie): images bit-for-bit with city96. |
| sd.cpp fingerprints: Ideogram 4, Krea 2, MiniMax, Qwen-Image 2.1 | ✅ All load (Ideogram 4 and Qwen-Image 2.1 on 4 GB need `--reserve-vram 1`). Also FLUX.2 klein 4B (sd.cpp) and FLUX.3 klein. |
| LoRA through the stock loaders | ✅ 13 jobs (Flux schnell/dev, Z-Image, 1–2 LoRAs), bit-for-bit with city96 and leejet. |
| `patch_dtype`, `patch_on_device` | ✅ 8 combinations, bit-for-bit with city96, same speed. |
| IQ1/IQ2/IQ3, TQ in torch | ✅ TQ1_0/TQ2_0 bit-for-bit with city96, 6.5–7.3× faster. IQ2_XS/IQ2_XXS/IQ1_S 10–13× faster, the difference is rounding. On CPU, IQ3_XXS is 2.6× faster than city96. |
| LTX-2.5 in full, two stages, on 4 GB | ✅ 1280×704×97 with audio: Next 339 s, city96 960 s, latents bit-for-bit. With the template's decode tiles both run out of memory on 4 GB — 256 tiles are needed. |

## Verdict on the README

- **Confirmed:**
  - the main promise — bit-for-bit with city96 on regular quants;
  - torch kernels for IQ/TQ and their speedup;
  - the mmap mechanism for models larger than RAM;
  - compatibility with LTX-2.5, MiniMax H3, Qwen-Image and almost all the listed text encoders;
  - pytest on 0.13, 0.17.1, 0.19.
- **Wording to fix:**
  - the LTX time is the whole sampling, not a step, and the speedup is 2–3.7×;
  - a caveat for IQ1–IQ3;
  - a caveat for slow disks;
  - Qwen3-VL-32B: "only Next" is wrong;
  - the ChrisColeTech OOM does not reproduce;
  - pytest on master.
- **Does not work:** the Mistral 3 / Ministral-3 text encoder on ComfyUI ≥ 0.42 (a fix is ready, [ISSUES N1](ISSUES.md#n1-ministral-3--mistral-3-keyerror-default_num_special_tokens)).
