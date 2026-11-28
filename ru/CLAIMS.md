# Проверка утверждений README Next

[English](../CLAIMS.md) · **Русский**

[← К оглавлению](README.md)

Каждое утверждение из README Next (на коммите `29360ec`) против того, что получилось на стенде. ✅ — подтверждено, ⚠️ — подтверждено с оговорками, ❌ — не подтвердилось. Ссылки ведут в [RESULTS.md](RESULTS.md) к подробностям, а исправления и предложения собраны в [ISSUES.md](ISSUES.md).

| Утверждение | Результат |
|---|---|
| Результат бит в бит как у upstream (Anima, с LoRA и без) | ✅ Подтверждено шире: 268/269 заданий на 5 архитектурах, 2 версиях torch, 2 версиях ComfyUI, 6 наборах флагов. ⚠️ Для файлов IQ1/IQ2/IQ3 (Unsloth UD) неверно: картинка отличается на уровне округления, в README это стоит оговорить. |
| IQ1/IQ2/IQ3 в torch, бит в бит с gguf-py | ✅ В fp32 бит в бит (микробенч + pytest). В fp16/bf16 — с обычным округлением torch-ядер. |
| Шаг Anima Q4_K_M 64×64 латент: 639 мс вместо 724 (−12%) | ✅ В этом тесте 617 против 683 мс (−10%). |
| Пиковая VRAM не выше | ✅ |
| Q4_K 4.5/4.5/0.8 мс, Q6_K 6.3/6.3/2.8, IQ3_XXS 735 → 11.6 мс | ✅ В этом тесте Q4_K 4.4/3.9/1.1, Q6_K 5.9/5.2/2.1, IQ3_XXS 888 → 10.5 мс. |
| LTX-2.5: «a step takes 547–580 s with upstream… 114–129 s with GGUF-Next» | ⚠️ Механизм подтверждён (контроль `GGUF_RELEASE_MMAP=1`), но: (1) это время всего сэмплинга из 8 шагов, а не одного шага, формулировка в README ошибочна; (2) в этом тесте city96 435–482 с, Next 129–229 с, то есть ускорение в 2–3.7 раза, а не в 4.2–5. |
| Модель больше свободной RAM остаётся в mmap; `GGUF_RELEASE_MMAP=1` копирует | ✅ Обычная RAM 5.2 против 10.6 ГБ, swap 0.3 против 22–30 ГБ. Обратная сторона (README её упоминает): на Flux Q8_0 шаг медленнее в 1.4–2.8 раза, но полное время меньше. ❌ **Это верно только для быстрого диска.** С HDD тот же механизм делает Next медленнее city96 в 2–3 раза: Flux, LTX и MiniMax, раздел [§7](RESULTS.md#7-модели-на-медленном-диске-сьюты-15a15b15c). В README нужна оговорка, а лучше — проверка типа диска. |
| `compile_dequant` меняет мелкие детали, как TorchCompileModel | ✅ Детали меняются (1 из 2 сидов). Ядра быстрее в 4–10 раз, но в генерации Anima выигрыша нет. |
| molbal отличается от city96, и не из-за Triton-бэкенда | ✅ Подтверждено на 89 заданиях; с выключенным бэкендом то же. Источник — путь DynamicVRAM/QuantizedTensor (как у Nif00). |
| ChrisColeTech бит в бит с city96 на Anima; нужен OpenCV | ✅ Плюс новые проблемы: torchaudio и неразрешимые requirements. |
| Gemma 4: city96/leejet отвергают, Nif00 KeyError, molbal и Next работают | ✅ Совпадает (ChrisColeTech на Gemma 4 не проверялся). |
| LTX-2.5 Q4_K_M грузится во всех 6 паках | ✅ city96, Next, leejet, molbal, Nif00 — stage 1 проходит. |
| MiniMax H3 Q4_K: city96 и Nif00 ❌ unknown architecture, остальные ✅ | ✅ Подтверждено. Все работающие паки дают одинаковый латент бит в бит. |
| Qwen2.5-VL-7B: кодирование бит в бит у city96, leejet, molbal, Next; ChrisColeTech — CUDA OOM | ✅ Бит в бит подтверждено (также у calcuis и RealRebelAI). ❌ ChrisColeTech в этом тесте отработал без OOM (пик 3.3 ГБ). |
| Qwen3-VL-32B: city96 TypeError, leejet wrong keys, ChrisColeTech wrong sizes — подтверждено. Nif00 и molbal — CUDA OOM; «only GGUF-Next runs the Qwen3-VL-32B encoder of MiniMax H3 on 4 GB» | ❌ Не воспроизводится: molbal и Nif00 кодируют на 4 ГБ и в режиме по умолчанию, и с длинным промптом шаблона. Next при этом самый быстрый (20 с против 50 и 101) и самый экономный по VRAM (1.8 ГБ) и RAM. |
| 22 pytest-кейса проходят на gguf 0.13 и 0.19, CPU и CUDA, с компиляцией | ✅ 22/22 на обоих. |
| …и на gguf 0.17.1 и master | ✅ 0.17.1: 22/22. ❌ master: 21/22 на RTX 3050 — `test_compile_path` падает на F8_E4M3 (Triton без fp8e4nv на sm_86), раздел [§8.7](RESULTS.md#87-версии-gguf-сьют-16c-и-pytest). Картинки с master бит в бит как с 0.19.0. |
| Энкодеры: + Gemma 2, Qwen2, Mistral 3, Qwen3-VL | ✅ Gemma 2 (Neta Lumina) — только Next. ✅ Qwen3-VL 4B/8B (Krea 2, FLUX.3 klein, Ideogram 4, Qwen-Image 2.1), molbal даёт тот же тензор бит в бит. ❌ **Mistral 3 (Ministral-3 3B, ERNIE-Image) не грузится** на ComfyUI 0.42.1: `KeyError: 'default_num_special_tokens'`, фикс в [§8.3](RESULTS.md#83-баг-next-ministral-3--ernie-image-не-загружается). Qwen2 не проверялся. |
| Llama, Gemma 3 | ✅ Llama 3.1 8B (HiDream): бит в бит у всех 5 паков. ✅ Gemma 3 4B (NewBie) работает; сравнение паков мешает недетерминизм самого NewBie. |
| Dual/Triple/QuadrupleCLIPLoader (GGUF) | ✅ Triple (SD3.5 Medium/Large), Quadruple (HiDream), Dual (HV1.5, Flux, NewBie): картинки бит в бит с city96. |
| Отпечатки sd.cpp: Ideogram 4, Krea 2, MiniMax, Qwen-Image 2.1 | ✅ Все грузятся (Ideogram 4 и Qwen-Image 2.1 на 4 ГБ — с `--reserve-vram 1`). Также FLUX.2 klein 4B (sd.cpp) и FLUX.3 klein. |
| LoRA через стоковые загрузчики | ✅ 13 заданий (Flux schnell/dev, Z-Image, 1–2 LoRA), бит в бит с city96 и leejet. |
| `patch_dtype`, `patch_on_device` | ✅ 8 комбинаций, бит в бит с city96, скорость одинакова. |
| IQ1/IQ2/IQ3, TQ в torch | ✅ TQ1_0/TQ2_0 бит в бит с city96, в 6.5–7.3 раза быстрее. IQ2_XS/IQ2_XXS/IQ1_S в 10–13 раз быстрее, отличие — округление. На CPU IQ3_XXS в 2.6 раза быстрее city96. |
| LTX-2.5 полностью, в две стадии, на 4 ГБ | ✅ 1280×704×97 со звуком: Next 339 с, city96 960 с, латенты бит в бит. С тайлами декода из шаблона на 4 ГБ OOM у обоих — нужны тайлы 256. |

## Итог по README

- **Подтверждено:**
  - главное обещание — бит в бит с city96 на обычных квантах;
  - torch-ядра для IQ/TQ и их ускорение;
  - механизм mmap для моделей больше RAM;
  - совместимость с LTX-2.5, MiniMax H3, Qwen-Image и почти всеми заявленными энкодерами;
  - pytest на 0.13, 0.17.1, 0.19.
- **Нужно поправить формулировки:**
  - время LTX — это весь сэмплинг, а не шаг, и ускорение в 2–3.7 раза;
  - оговорка про IQ1–IQ3;
  - оговорка про медленный диск;
  - Qwen3-VL-32B — «только Next» неверно;
  - ChrisColeTech OOM не воспроизводится;
  - pytest на master.
- **Не работает:** энкодер Mistral 3 / Ministral-3 на ComfyUI ≥ 0.42 (исправление готово, [ISSUES N1](ISSUES.md#n1-ministral-3--mistral-3-keyerror-default_num_special_tokens)).
