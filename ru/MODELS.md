# Модели

[English](../MODELS.md) · **Русский**

[← К оглавлению](README.md)

Полный список файлов, которые реально загружались в заданиях: **119 файлов**. Список собран из `api_prompt` всех `job.json`, архивные прогоны не учитывались; mmproj добавлены отдельно, потому что они подгружаются неявно рядом с энкодером. Размеры — в ГБ (10⁹ байт).

- **Источник** — репозиторий Hugging Face и путь файла в нём. Файлы из рабочей установки автора Next взяты как есть; источник для них в стенде не записан, поэтому их идентичность фиксирует sha256.
- **sha256** — в таблицах первые 12 знаков; полные хэши — в [models.tsv](../models.tsv) рядом с этим файлом.
- **Сьюты** — номера сьютов, где файл использовался (см. [SUITES.md](SUITES.md)).

| Категория | Файлов |
|---|---|
| Диффузионные модели (UNet / DiT) | 58 |
| Текстовые энкодеры и mmproj | 37 |
| VAE | 12 |
| LoRA | 11 |
| Латентные апсемплеры | 1 |

- [Диффузионные модели](#диффузионные-модели)
- [Текстовые энкодеры](#текстовые-энкодеры)
- [VAE, LoRA, апсемплер](#vae-lora-апсемплер)
- [Сьют 16a: 16 моделей по официальным шаблонам](#сьют-16a-16-моделей-по-официальным-шаблонам)
- [Параметры генерации основных моделей](#параметры-генерации-основных-моделей)
- [Синтетические кванты](#синтетические-кванты)

## Диффузионные модели

| Модель | Файл | Квант | Размер | Источник | sha256 | Сьюты |
|---|---|---|---|---|---|---|
| Anima base v1.0 | `anima-base-v1.0-Q4_K_M.gguf` | Q4_K_M | 1.38 | [Abiray/Anima-base-v1.0-GGUF](https://huggingface.co/Abiray/Anima-base-v1.0-GGUF) `anima-base-v1.0-Q4_K_M.gguf` | `bd56586c0d40` | 03 |
| Anima base v1.0 | `anima-base-v1.0-Q8_0.gguf` | Q8_0 | 2.24 | [Abiray/Anima-base-v1.0-GGUF](https://huggingface.co/Abiray/Anima-base-v1.0-GGUF) `anima-base-v1.0-Q8_0.gguf` | `462b91326831` | 03, 16b |
| Anima base v1.0 | `anima-base-v1.0.safetensors` | — | 4.18 | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) `split_files/diffusion_models/anima-base-v1.0.safetensors` | `bd43b7cffe1e` | 03 |
| Anima turbo v1.1 | `anima-turbo-v1.1-BF16-city96convert.gguf` | BF16 | 4.18 | собран для теста: city96 `tools/convert.py` без квантования | `68c37dd2c527` | 03 |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ1_S-synthetic.gguf` | IQ1_S | 0.44 | собран для теста, равномерная imatrix ([как](#синтетические-кванты)) | `be4fc54afe54` | 16b |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ2_XS-synthetic.gguf` | IQ2_XS | 0.64 | собран для теста, равномерная imatrix ([как](#синтетические-кванты)) | `475829f2e5d7` | 16b, 16c |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ2_XXS-synthetic.gguf` | IQ2_XXS | 0.57 | собран для теста, равномерная imatrix ([как](#синтетические-кванты)) | `cf0aa2ad1adf` | 16b |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ3_M-synthetic.gguf` | IQ3_M | 0.93 | собран для теста, без imatrix ([как](#синтетические-кванты)) | `86db8e7f2cac` | 03 |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ3_XXS-synthetic.gguf` | IQ3_XXS | 0.83 | собран для теста, без imatrix ([как](#синтетические-кванты)) | `794caa8c752e` | 03, 08, 16c, 20e |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ4_NL-synthetic.gguf` | IQ4_NL | 1.20 | собран для теста, без imatrix ([как](#синтетические-кванты)) | `bd3b7be6af45` | 03 |
| Anima turbo v1.1 | `anima-turbo-v1.1-IQ4_XS-synthetic.gguf` | IQ4_XS | 1.14 | собран для теста, без imatrix ([как](#синтетические-кванты)) | `7651883a6664` | 03, 08 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q2_K-city96tools.gguf` | Q2_K | 0.74 | собран для теста city96-инструментами ([как](#синтетические-кванты)) | `13b9244aa7c4` | 03 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q3_K_M.gguf` | Q3_K_M | 1.02 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q3_K_M.gguf` | `69af190a5ac1` | 01, 02, 08, 10 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q4_0.gguf` | Q4_0 | 1.24 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q4_0.gguf` | `8e57a293c367` | 01 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q4_K_M.gguf` | Q4_K_M | 1.38 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q4_K_M.gguf` | `709fceeec6b4` | 00, 01, 02, 03, 08, 09, 10, 11, 16c, 20c, 20e |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q5_0.gguf` | Q5_0 | 1.49 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q5_0.gguf` | `fccd191beb53` | 01 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q5_K_M.gguf` | Q5_K_M | 1.56 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q5_K_M.gguf` | `1169ea9a0e9f` | 01 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q6_K.gguf` | Q6_K | 1.74 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q6_K.gguf` | `0b916b154454` | 01 |
| Anima turbo v1.1 | `anima-turbo-v1.1-Q8_0.gguf` | Q8_0 | 2.24 | [vanes430/Anima-Turbo-V1.1-GGUF](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) `anima-turbo-v1.1-Q8_0.gguf` | `74d6c9251f34` | 01, 02, 03, 08, 10, 20e |
| Anima turbo v1.1 | `anima-turbo-v1.1-TQ1_0-synthetic.gguf` | TQ1_0 | 0.47 | собран для теста, равномерная imatrix ([как](#синтетические-кванты)) | `d0166904dbf5` | 16b, 16c |
| Anima turbo v1.1 | `anima-turbo-v1.1-TQ2_0-synthetic.gguf` | TQ2_0 | 0.57 | собран для теста, равномерная imatrix ([как](#синтетические-кванты)) | `209bcc70fd65` | 16b |
| Anima turbo v1.1 | `anima-turbo-v1.1.safetensors` | — | 4.18 | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) `split_files/diffusion_models/anima-turbo-v1.1.safetensors` | `fba11953276b` | 00, 01, 03, 08, 10, 20e |
| Z-Image Turbo | `z-image-turbo-Q2_K.gguf` | Q2_K | 2.31 | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `z-image-turbo-Q2_K.gguf` | `84e9fc7512a7` | 04 |
| Z-Image Turbo | `z-image-turbo-Q3_K_M.gguf` | Q3_K_M | 2.70 | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `z-image-turbo-Q3_K_M.gguf` | `398853e879a1` | 04 |
| Z-Image Turbo | `z-image-turbo-Q4_0.gguf` | Q4_0 | 4.59 | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `z-image-turbo-Q4_0.gguf` | `3da2a7650cbe` | 04 |
| Z-Image Turbo | `z-image-turbo-Q4_K_M.gguf` | Q4_K_M | 3.85 | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `z-image-turbo-Q4_K_M.gguf` | `4ab6bceb1f0b` | 04, 08, 09, 10, 16c, 18a, 20a |
| Z-Image Turbo | `z-image-turbo-Q5_K_M.gguf` | Q5_K_M | 4.62 | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `z-image-turbo-Q5_K_M.gguf` | `53b6f401c922` | 04 |
| Z-Image Turbo | `z-image-turbo-Q8_0.gguf` | Q8_0 | 7.22 | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) `z-image-turbo-Q8_0.gguf` | `f163d60b0eb4` | 04, 10, 11, 15a, 15c, 17b, 17c, 17d, 18a, 20a |
| Z-Image Turbo | `z_image_turbo_bf16.safetensors` | bf16 | 12.31 | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) `split_files/diffusion_models/z_image_turbo_bf16.safetensors` | `2407613050b8` | 04 |
| FLUX.1 schnell | `flux1-schnell-bf16.safetensors` | bf16 | 23.78 | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) `flux1-schnell.safetensors` | `9403429e0052` | 20b |
| FLUX.1 schnell | `flux1-schnell-Q2_K.gguf` | Q2_K | 4.01 | [city96/FLUX.1-schnell-gguf](https://huggingface.co/city96/FLUX.1-schnell-gguf) `flux1-schnell-Q2_K.gguf` | `a385011cab74` | 05 |
| FLUX.1 schnell | `flux1-schnell-Q4_K_S.gguf` | Q4_K_S | 6.78 | [city96/FLUX.1-schnell-gguf](https://huggingface.co/city96/FLUX.1-schnell-gguf) `flux1-schnell-Q4_K_S.gguf` | `4fd16477b3a5` | 05, 16c, 18a, 20a, 20c |
| FLUX.1 schnell | `flux1-schnell-Q8_0.gguf` | Q8_0 | 12.69 | [city96/FLUX.1-schnell-gguf](https://huggingface.co/city96/FLUX.1-schnell-gguf) `flux1-schnell-Q8_0.gguf` | `f6694941193b` | 05, 15a, 15c, 17b, 17c, 17d, 18a, 20a |
| FLUX.1 dev | `flux1-dev-Q4_K_S.gguf` | Q4_K_S | 6.81 | [city96/FLUX.1-dev-gguf](https://huggingface.co/city96/FLUX.1-dev-gguf) `flux1-dev-Q4_K_S.gguf` | `75bb19459b52` | 16a, 17b, 18a |
| FLUX.2 klein 4B | `flux-2-klein-4b-Q4_0.gguf` | Q4_0 | 2.46 | [leejet/FLUX.2-klein-4B-GGUF](https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF) `flux-2-klein-4b-Q4_0.gguf` | `d1023499ef3f` | 16a |
| FLUX.3 klein | `flux3-image-klein-Q4_0.gguf` | Q4_0 | 3.51 | [leejet/flux-3-image-klein-GGUF](https://huggingface.co/leejet/flux-3-image-klein-GGUF) `flux3-image-klein-Q4_0.gguf` | `22d0b1fa05f5` | 16a |
| Wan 2.2 TI2V 5B | `Wan2.2-TI2V-5B-Q3_K_S.gguf` | Q3_K_S | 2.29 | [QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) `Wan2.2-TI2V-5B-Q3_K_S.gguf` | `2cc11c77652b` | 06 |
| Wan 2.2 TI2V 5B | `Wan2.2-TI2V-5B-Q4_K_M.gguf` | Q4_K_M | 3.43 | [QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) `Wan2.2-TI2V-5B-Q4_K_M.gguf` | `95b19697b7f9` | 06, 20a |
| Wan 2.2 TI2V 5B | `Wan2.2-TI2V-5B-Q8_0.gguf` | Q8_0 | 5.40 | [QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) `Wan2.2-TI2V-5B-Q8_0.gguf` | `57bece983817` | 06 |
| Wan 2.2 TI2V 5B | `wan2.2_ti2v_5B_fp16.safetensors` | fp16 | 10.00 | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) `split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors` | `456f901338bd` | 06 |
| Wan 2.2 T2V A14B | `Wan2.2-T2V-A14B-HighNoise-Q3_K_M.gguf` | Q3_K_M | 7.17 | [QuantStack/Wan2.2-T2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF) `HighNoise/Wan2.2-T2V-A14B-HighNoise-Q3_K_M.gguf` | `0a1166c94296` | 17a |
| Wan 2.2 T2V A14B | `Wan2.2-T2V-A14B-LowNoise-Q3_K_M.gguf` | Q3_K_M | 7.17 | [QuantStack/Wan2.2-T2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF) `LowNoise/Wan2.2-T2V-A14B-LowNoise-Q3_K_M.gguf` | `13bf25ca46c9` | 17a |
| LTX-2.5 22B | `LTX-2.5-Distilled-Q4_K_M.gguf` | Q4_K_M | 15.69 | файл автора Next ¹ | `0f51eb0d82b1` | 07b, 07c, 15b, 16d, 17e |
| MiniMax H3 | `minimax_h3_fl2va_pruned-Q4_K.gguf` | Q4_K | 11.42 | файл автора Next ¹ | `dd948e08ad0b` | 12c, 14, 15b, 17e, 18b |
| Qwen-Image 20B | `Qwen_Image-Q3_K_M.gguf` | Q3_K_M | 9.68 | [QuantStack/Qwen-Image-GGUF](https://huggingface.co/QuantStack/Qwen-Image-GGUF) `Qwen_Image-Q3_K_M.gguf` | `d9958f02f4ff` | 16a |
| Qwen-Image 20B | `qwen_image_2.1-Q4_0.gguf` | Q4_0 | 4.20 | [leejet/Qwen-Image-2.1-GGUF](https://huggingface.co/leejet/Qwen-Image-2.1-GGUF) `qwen_image_2.1-Q4_0.gguf` | `8d992dc95dcb` | 16a, 20f |
| Qwen-Image 2.1 | `qwen-image-2.1-turbo-Q4_K_M.gguf` | Q4_K_M | 4.20 | [unsloth/Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) `qwen-image-2.1-turbo-Q4_K_M.gguf` | `8940e8b522af` | 16a, 20f |
| ERNIE-Image Turbo | `ernie-image-turbo-Q4_K_M.gguf` | Q4_K_M | 5.02 | [unsloth/ERNIE-Image-Turbo-GGUF](https://huggingface.co/unsloth/ERNIE-Image-Turbo-GGUF) `ernie-image-turbo-Q4_K_M.gguf` | `ed3e035b631d` | 16a, 20f |
| NetaYume Lumina v2plus | `NetaYumev2plus_unet_q4_k_m.gguf` | Q4_K_M | 2.13 | [Immac/NetaYume-Lumina-Image-2.0-GGUF](https://huggingface.co/Immac/NetaYume-Lumina-Image-2.0-GGUF) `NetaYumev2plus_unet_q4_k_m.gguf` | `bf99651268b8` | 16a |
| NewBie Exp0.1 | `NewBie-Image-Exp0.1-bf16.safetensors` | bf16 | 6.97 | [Comfy-Org/NewBie-Image-Exp0.1](https://huggingface.co/Comfy-Org/NewBie-Image-Exp0.1) `split_files/diffusion_models/NewBie-Image-Exp0.1-bf16.safetensors` | `b8ed0f26c0b9` | 16a, 20g |
| HiDream-I1 Fast | `hidream-i1-fast-Q3_K_M.gguf` | Q3_K_M | 8.77 | [city96/HiDream-I1-Fast-gguf](https://huggingface.co/city96/HiDream-I1-Fast-gguf) `hidream-i1-fast-Q3_K_M.gguf` | `a68cffe2b34e` | 16a |
| SD3.5 Medium | `sd3.5_medium-Q4_K_M.gguf` | Q4_K_M | 1.79 | [city96/stable-diffusion-3.5-medium-gguf](https://huggingface.co/city96/stable-diffusion-3.5-medium-gguf) `sd3.5_medium-Q4_K_M.gguf` | `52583387a77e` | 16a |
| SD3.5 Large Turbo | `sd3.5_large_turbo-Q4_0.gguf` | Q4_0 | 4.77 | [city96/stable-diffusion-3.5-large-turbo-gguf](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf) `sd3.5_large_turbo-Q4_0.gguf` | `ac5e330d0e37` | 16a |
| Chroma1-HD | `Chroma1-HD-Q4_K_M.gguf` | Q4_K_M | 5.57 | [silveroxides/Chroma1-HD-GGUF](https://huggingface.co/silveroxides/Chroma1-HD-GGUF) `Chroma1-HD-Q4_K_M.gguf` | `086f561e371d` | 16a |
| Krea 2 Turbo | `Krea-2-Turbo-Q4_K_M.gguf` | Q4_K_M | 7.22 | [realrebelai/KREA-2_GGUFs](https://huggingface.co/realrebelai/KREA-2_GGUFs) `TURBO/Krea-2-Turbo-Q4_K_M.gguf` | `273a98be1afe` | 16a |
| Ideogram 4 | `ideogram4-Q4_0.gguf` | Q4_0 | 5.64 | [leejet/ideogram-4-GGUF](https://huggingface.co/leejet/ideogram-4-GGUF) `ideogram4-Q4_0.gguf` | `08431d93824e` | 16a, 20f |
| Ideogram 4 | `ideogram4_uncond-Q4_0.gguf` | Q4_0 | 5.64 | [leejet/ideogram-4-GGUF](https://huggingface.co/leejet/ideogram-4-GGUF) `ideogram4_uncond-Q4_0.gguf` | `2ac9c57c32de` | 16a, 20f |
| HunyuanVideo 1.5 480p | `hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf` | Q4_K_M | 5.09 | [jayn7/HunyuanVideo-1.5_T2V_480p-GGUF](https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF) `480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf` | `3b6c3a2703b0` | 16a |

¹ Файл из рабочей установки автора Next. Репозиторий-источник в стенде не записан, идентичность фиксирует sha256.

Файлы `hdd/…` в сьютах 15, 17d, 17e — побайтные копии тех же файлов на HDD.

## Текстовые энкодеры

| Энкодер (для какой модели) | Файл | Квант | Размер | Источник | sha256 | Сьюты |
|---|---|---|---|---|---|---|
| T5-XXL v1.1 | `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | Q4_K_M | 2.90 | [city96/t5-v1_1-xxl-encoder-gguf](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf) `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | `6be2b0b7e2de` | 05 |
| T5-XXL v1.1 | `t5-v1_1-xxl-encoder-Q8_0.gguf` | Q8_0 | 5.06 | [city96/t5-v1_1-xxl-encoder-gguf](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf) `t5-v1_1-xxl-encoder-Q8_0.gguf` | `9ec60f602853` | 05, 15a, 15c, 16a, 16c, 17b, 17c, 17d, 18a, 20a, 20b, 20c, 20d |
| UMT5-XXL | `umt5-xxl-encoder-Q4_K_M.gguf` | Q4_K_M | 3.66 | [city96/umt5-xxl-encoder-gguf](https://huggingface.co/city96/umt5-xxl-encoder-gguf) `umt5-xxl-encoder-Q4_K_M.gguf` | `17cf97a5bbbc` | 06 |
| UMT5-XXL | `umt5-xxl-encoder-Q8_0.gguf` | Q8_0 | 6.04 | [city96/umt5-xxl-encoder-gguf](https://huggingface.co/city96/umt5-xxl-encoder-gguf) `umt5-xxl-encoder-Q8_0.gguf` | `2521d4de0bf9` | 06, 17a, 20a, 20d |
| Qwen3 0.6B (Anima) | `Qwen3-0.6B-Base.IQ4_XS.gguf` | IQ4_XS | 0.37 | [mradermacher/Qwen3-0.6B-Base-GGUF](https://huggingface.co/mradermacher/Qwen3-0.6B-Base-GGUF) `Qwen3-0.6B-Base.IQ4_XS.gguf` | `0ac59732046a` | 03 |
| Qwen3 0.6B (Anima) | `Qwen3-0.6B-Base.Q4_K_M.gguf` | Q4_K_M | 0.40 | [mradermacher/Qwen3-0.6B-Base-GGUF](https://huggingface.co/mradermacher/Qwen3-0.6B-Base-GGUF) `Qwen3-0.6B-Base.Q4_K_M.gguf` | `1c728e4fe4ab` | 03 |
| Qwen3 0.6B (Anima) | `Qwen3-0.6B-Base.Q8_0.gguf` | Q8_0 | 0.64 | [mradermacher/Qwen3-0.6B-Base-GGUF](https://huggingface.co/mradermacher/Qwen3-0.6B-Base-GGUF) `Qwen3-0.6B-Base.Q8_0.gguf` | `4b088f1793f6` | 03 |
| Qwen3 0.6B (Anima) | `qwen_3_06b_base.safetensors` | — | 1.19 | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) `split_files/text_encoders/qwen_3_06b_base.safetensors` | `cd2a512003e2` | 00, 01, 02, 03, 08, 09, 10, 11, 16b, 16c, 20c, 20e |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-IQ4_XS.gguf` | IQ4_XS | 2.27 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-IQ4_XS.gguf` | `82aa8394fd5b` | 04 |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-Q4_K_M.gguf` | Q4_K_M | 2.50 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-Q4_K_M.gguf` | `f6f851777709` | 04, 08, 10 |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-Q8_0.gguf` | Q8_0 | 4.28 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-Q8_0.gguf` | `eed555233267` | 04, 16a, 20d |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-UD-IQ1_M.gguf` | UD-IQ1_M | 1.14 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-UD-IQ1_M.gguf` | `be85300f9bee` | 04 |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-UD-IQ1_S.gguf` | UD-IQ1_S | 1.08 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-UD-IQ1_S.gguf` | `bdc1138cb754` | 04, 16c, 20d |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-UD-IQ2_M.gguf` | UD-IQ2_M | 1.53 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-UD-IQ2_M.gguf` | `c9ae27462f4e` | 04, 16c |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-UD-IQ2_XXS.gguf` | UD-IQ2_XXS | 1.26 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-UD-IQ2_XXS.gguf` | `2c41173a2bcd` | 04, 08, 10, 20d |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-UD-IQ3_XXS.gguf` | UD-IQ3_XXS | 1.67 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-UD-IQ3_XXS.gguf` | `f288d0748fca` | 04 |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `Qwen3-4B-UD-Q4_K_XL.gguf` | UD-Q4_K_XL | 2.55 | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) `Qwen3-4B-UD-Q4_K_XL.gguf` | `f6e3fb6c2cdc` | 04 |
| Qwen3 4B (Z-Image, FLUX.2 klein) | `qwen_3_4b.safetensors` | — | 8.04 | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) `split_files/text_encoders/qwen_3_4b.safetensors` | `6c671498573a` | 04, 09, 10, 11, 15a, 15c, 17b, 17c, 17d, 18a, 20a |
| Qwen2.5-VL 7B (Qwen-Image, HV1.5) | `Qwen2.5-VL-7B-Instruct-abliterated.mmproj-f16.gguf` | f16 | 1.35 | файл автора Next ¹ | `9aba1fb82e0f` | 12a, 16a, 20d |
| Qwen2.5-VL 7B (Qwen-Image, HV1.5) | `Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf` | Q4_K_M | 4.68 | файл автора Next ¹ | `adc8b3a04786` | 12a, 16a, 20d |
| Qwen3-VL 4B (Krea 2, FLUX.3 klein) | `mmproj-F16.gguf (Qwen3-VL-4B)` | F16 | 0.84 | [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF) `mmproj-F16.gguf` | `1b9f4e92f0fb` | 16a, 20d |
| Qwen3-VL 4B (Krea 2, FLUX.3 klein) | `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | Q4_K_M | 2.50 | [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF) `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | `d4dcd426bfba` | 16a, 20d |
| Qwen3-VL 8B (Ideogram 4, Qwen-Image 2.1) | `mmproj-F16.gguf (Qwen3-VL-8B)` | F16 | 1.16 | [unsloth/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF) `mmproj-F16.gguf` | `d406d03ebabe` | 16a, 20d, 20f |
| Qwen3-VL 8B (Ideogram 4, Qwen-Image 2.1) | `Qwen3-VL-8B-Instruct-Q4_K_M.gguf` | Q4_K_M | 5.03 | [unsloth/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF) `Qwen3-VL-8B-Instruct-Q4_K_M.gguf` | `108e7ff92b78` | 16a, 20d, 20f |
| Qwen3-VL 32B (MiniMax H3) | `Qwen3-VL-32B-Instruct-MiniMax-H3-L0-49-mmproj-BF16.gguf` | BF16 | 1.20 | файл автора Next ¹ | `f42400deb870` | 12b, 12d, 14, 18b |
| Qwen3-VL 32B (MiniMax H3) | `Qwen3-VL-32B-Instruct-MiniMax-H3-L0-49-UD-Q2_K_XL.gguf` | UD-Q2_K_XL | 9.57 | файл автора Next ¹ | `1ec1ff5754c4` | 12b, 12d, 14, 18b |
| Gemma 2 2B (NetaYume Lumina) | `gemma-2-2b-it-Q8_0.gguf` | Q8_0 | 2.78 | [bartowski/gemma-2-2b-it-GGUF](https://huggingface.co/bartowski/gemma-2-2b-it-GGUF) `gemma-2-2b-it-Q8_0.gguf` | `2d448a9aab89` | 16a, 20d |
| Gemma 3 4B (NewBie) | `gemma-3-4b-it-Q8_0.gguf` | Q8_0 | 4.13 | [unsloth/gemma-3-4b-it-GGUF](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF) `gemma-3-4b-it-Q8_0.gguf` | `81bf0583ab5b` | 16a, 20g |
| Gemma 4 12B (LTX-2.5) | `gemma4-12b-with-proj-ltx-2.5-Q5_K_M.gguf` | Q5_K_M | 9.51 | файл автора Next ¹ | `1d35d4fbfa34` | 07a |
| Llama 3.1 8B (HiDream) | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | Q4_K_M | 4.92 | [bartowski/Meta-Llama-3.1-8B-Instruct-GGUF](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | `7b064f5842bf` | 16a, 20d |
| Ministral-3 3B (ERNIE-Image) | `Ministral-3-3B-Base-2512.Q8_0.gguf` | Q8_0 | 3.65 | [mradermacher/Ministral-3-3B-Base-2512-GGUF](https://huggingface.co/mradermacher/Ministral-3-3B-Base-2512-GGUF) `Ministral-3-3B-Base-2512.Q8_0.gguf` | `c1ebaae8988c` | 16a, 20d, 20f |
| CLIP-L | `clip_l.safetensors` | — | 0.25 | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) `clip_l.safetensors` | `660c6f5b1aba` | 05, 15a, 15c, 16a, 16c, 17b, 17c, 17d, 18a, 20a, 20b, 20c |
| CLIP-L | `clip_l_hidream.safetensors` | — | 0.25 | [Comfy-Org/HiDream-I1_ComfyUI](https://huggingface.co/Comfy-Org/HiDream-I1_ComfyUI) `split_files/text_encoders/clip_l_hidream.safetensors` | `706fdb88e22e` | 16a |
| CLIP-G | `clip_g.safetensors` | — | 1.39 | [Comfy-Org/stable-diffusion-3.5-fp8](https://huggingface.co/Comfy-Org/stable-diffusion-3.5-fp8) `text_encoders/clip_g.safetensors` | `ec310df2af79` | 16a |
| CLIP-G | `clip_g_hidream.safetensors` | — | 1.39 | [Comfy-Org/HiDream-I1_ComfyUI](https://huggingface.co/Comfy-Org/HiDream-I1_ComfyUI) `split_files/text_encoders/clip_g_hidream.safetensors` | `3771e70e3645` | 16a |
| ByT5 small glyph (HV1.5) | `byt5_small_glyphxl_fp16.safetensors` | fp16 | 0.44 | [Comfy-Org/HunyuanVideo_1.5_repackaged](https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged) `split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors` | `516910bb4c9b` | 16a |
| Jina CLIP v2 (NewBie) | `jina_clip_v2_bf16.safetensors` | bf16 | 1.12 | [Comfy-Org/NewBie-Image-Exp0.1](https://huggingface.co/Comfy-Org/NewBie-Image-Exp0.1) `split_files/text_encoders/jina_clip_v2_bf16.safetensors` | `149c302aecd9` | 16a, 20g |

¹ Файл из рабочей установки автора Next. Репозиторий-источник в стенде не записан, идентичность фиксирует sha256.

mmproj-файлы Qwen2.5-VL, Qwen3-VL 4B/8B и Qwen3-VL-32B лежат в той же папке, что и энкодер. Next, molbal и Nif00 находят их сами, leejet без mmproj Qwen3-VL не грузит.

## VAE, LoRA, апсемплер

| Категория | Файл | Размер | Источник | sha256 | Сьюты |
|---|---|---|---|---|---|
| VAE | `ae.safetensors` | 0.34 | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) `split_files/vae/ae.safetensors` | `afc8e28272cd` | 04, 05, 08, 09, 10, 11, 15a, 15c, 16a, 16c, 17b, 17c, 17d, 18a, 20a, 20b, 20c, 20g |
| VAE | `flux2-vae.safetensors` | 0.34 | [Comfy-Org/flux2-dev](https://huggingface.co/Comfy-Org/flux2-dev) `split_files/vae/flux2-vae.safetensors` | `d64f3a68e1cc` | 16a, 20f |
| VAE | `hunyuanvideo15_vae_fp16.safetensors` | 2.52 | [Comfy-Org/HunyuanVideo_1.5_repackaged](https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged) `split_files/vae/hunyuanvideo15_vae_fp16.safetensors` | `e7c3091949c2` | 16a |
| VAE | `ltx-2.5-audio-vae-bf16.safetensors` | 0.36 | файл автора Next ¹ | `c52733d37f6a` | 07b, 07c, 13, 15b, 16d, 17e |
| VAE | `ltx-2.5-video-vae-bf16.safetensors` | 1.47 | файл автора Next ¹ | `847e14ca7f33` | 07b, 07c, 13, 15b, 16d, 17e |
| VAE | `minimax_h3_audio_vae_fp32.safetensors` | 0.61 | файл автора Next ¹ | `8e505d95dd15` | 13, 14, 18b |
| VAE | `minimax_h3_video_vae_fp16.safetensors` | 5.21 | файл автора Next ¹ | `7c1f131492e7` | 12b, 12d, 13, 14, 18b |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` | 0.68 | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) `vae/qwen_image_2.1_vae_bf16.safetensors` | `bb21f7473051` | 16a, 20f |
| VAE | `qwen_image_vae.safetensors` | 0.25 | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) `split_files/vae/qwen_image_vae.safetensors` | `a70580f0213e` | 00, 01, 02, 03, 08, 09, 10, 11, 16a, 16b, 16c, 20c, 20e |
| VAE | `sd35_vae.safetensors` | 0.17 | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) `vae/diffusion_pytorch_model.safetensors` | `8f53304a7933` | 16a |
| VAE | `wan2.2_vae.safetensors` | 1.41 | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) `split_files/vae/wan2.2_vae.safetensors` | `e40321bd36b9` | 06, 20a |
| VAE | `wan_2.1_vae.safetensors` | 0.25 | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) `split_files/vae/wan_2.1_vae.safetensors` | `2fc39d31359a` | 17a |
| LoRA | `anima-turbo-lora-v0.2.safetensors` | 0.15 | файл автора Next ¹ | `1b55e40bdb1d` | 03, 16b |
| LoRA | `Classic_Painting_Z_Image_Turbo_v1.safetensors` | 0.17 | [renderartist/Classic-Painting-Z-Image-Turbo-LoRA](https://huggingface.co/renderartist/Classic-Painting-Z-Image-Turbo-LoRA) `Classic_Painting_Z_Image_Turbo_v1_renderartist_1750.safetensors` | `8beebb73725e` | 18a |
| LoRA | `FLUX-dev-lora-add_details.safetensors` | 0.69 | [Shakker-Labs/FLUX.1-dev-LoRA-add-details](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-add-details) `FLUX-dev-lora-add_details.safetensors` | `6f0d6648babf` | 18a |
| LoRA | `flux_xlabs_realism_lora.safetensors` | 0.02 | [XLabs-AI/flux-RealismLora](https://huggingface.co/XLabs-AI/flux-RealismLora) `lora.safetensors` | `0a83a924b822` | 18a |
| LoRA | `hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors` | 0.34 | [Comfy-Org/HunyuanVideo_1.5_repackaged](https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged) `split_files/loras/hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors` | `8fef6f9b9f2f` | 16a |
| LoRA | `krea2_darkbrush.safetensors` | 0.47 | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) `loras/krea2_darkbrush.safetensors` | `f47c4316dd93` | 16a |
| LoRA | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1.96 | файл автора Next ¹ | `2339acdf19bf` | 14, 18b |
| LoRA | `pixel_art_style_z_image_turbo.safetensors` | 0.17 | [tarn59/pixel_art_style_lora_z_image_turbo](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo) `pixel_art_style_z_image_turbo.safetensors` | `09b1b45ceed0` | 18a |
| LoRA | `Qwen-Image-Lightning-8steps-V1.0.safetensors` | 1.70 | [lightx2v/Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning) `Qwen-Image-Lightning-8steps-V1.0.safetensors` | `07b5a9998814` | 16a |
| LoRA | `wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors` | 1.23 | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) `split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors` | `698321cb86bd` | 17a |
| LoRA | `wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors` | 1.23 | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) `split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors` | `ec95216e614b` | 17a |
| Латентные апсемплеры | `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1.00 | файл автора Next ¹ | `eb5a71fe4068` | 16d |

¹ Файл из рабочей установки автора Next. Репозиторий-источник в стенде не записан, идентичность фиксирует sha256.

## Сьют 16a: 16 моделей по официальным шаблонам

Для каждой модели — шаблон из `comfyui_workflow_templates` 0.11.89 и его параметры. Заменены только загрузчики (на GGUF-узлы) и файлы моделей. Промпты взяты из шаблонов, сид 42, 2–3 промпта на модель (первый — холодный старт).

| Модель | Шаблон | UNet | Энкодеры (узел) | VAE / LoRA | Размер | Сэмплинг |
|---|---|---|---|---|---|---|
| ERNIE-Image Turbo | `image_ernie_image_turbo` | `ernie-image-turbo-Q4_K_M.gguf` | Ministral-3 3B Base Q8_0 (`CLIPLoaderGGUF`, flux2) | flux2-vae | 1024² | 8 шагов euler/simple, cfg 1 |
| NetaYume Lumina v2plus | `image_netayume_lumina_t2i` | `NetaYumev2plus_unet_q4_k_m.gguf` | Gemma 2 2B it Q8_0 (lumina2) | ae | 1024² | 30 шагов res_multistep, cfg 4, shift 4 |
| NewBie Exp0.1 | `image_newbieimage_exp0_1-t2i` | `NewBie-Image-Exp0.1-bf16.safetensors` (стоковый загрузчик) | Gemma 3 4B it Q8_0 + Jina CLIP v2 (`DualCLIPLoaderGGUF`) | ae | 1024×1536 | 20 шагов res_multistep, cfg 5.5, shift 6 |
| HiDream-I1 Fast | `hidream_i1_fast` | `hidream-i1-fast-Q3_K_M.gguf` | CLIP-L + CLIP-G + T5 Q8_0 + Llama 3.1 8B Q4_K_M (`QuadrupleCLIPLoaderGGUF`) | ae | 1024² | 16 шагов lcm/normal, cfg 1, shift 3 |
| SD3.5 Medium | `sd3.5_simple_example` | `sd3.5_medium-Q4_K_M.gguf` | CLIP-L + CLIP-G + T5 Q8_0 (`TripleCLIPLoaderGGUF`) | sd35_vae | 1024² | 20 шагов euler/sgm_uniform, cfg 4.01 |
| SD3.5 Large Turbo | `sd3.5_simple_example` | `sd3.5_large_turbo-Q4_0.gguf` | то же | sd35_vae | 1024² | 4 шага euler/sgm_uniform, cfg 1 |
| Chroma1-HD | `image_chroma_text_to_image` | `Chroma1-HD-Q4_K_M.gguf` | T5 Q8_0 (chroma) + `T5TokenizerOptions` | ae | 1024² | 26 шагов euler/beta, cfg 3.5, shift 1 |
| FLUX.1 dev | `flux_dev_full_text_to_image` | `flux1-dev-Q4_K_S.gguf` | CLIP-L + T5 Q8_0 (`DualCLIPLoaderGGUF`) | ae | 1024² | 20 шагов euler/simple |
| FLUX.2 klein 4B | `image_flux2_klein_text_to_image` | `flux-2-klein-4b-Q4_0.gguf` (sd.cpp) | Qwen3-4B Q8_0 (flux2) | flux2-vae | 1024² | 4 шага euler, `Flux2Scheduler` |
| FLUX.3 klein | `image_flux3_klein_distilled_t2i` | `flux3-image-klein-Q4_0.gguf` | Qwen3-VL-4B Q4_K_M (flux3) | flux2-vae | 1024² | 16 шагов euler/simple, cfg 1 |
| Krea 2 Turbo | `image_krea2_turbo_t2i` | `Krea-2-Turbo-Q4_K_M.gguf` | Qwen3-VL-4B Q4_K_M (krea2) | qwen_image_vae; второе задание с LoRA `krea2_darkbrush` 0.8 | 1024² | 8 шагов euler/simple, cfg 1 |
| Ideogram 4 | `image_ideogram4_t2i` | `ideogram4-Q4_0.gguf` + `ideogram4_uncond-Q4_0.gguf` (sd.cpp) | Qwen3-VL-8B Q4_K_M (ideogram4) | flux2-vae | 1024² | 20 шагов euler, `Ideogram4Scheduler`, `DualModelGuider` cfg 7 |
| Qwen-Image 2.1 Turbo | `image_qwen_image_2_1_turbo_t2i` | `qwen-image-2.1-turbo-Q4_K_M.gguf` | Qwen3-VL-8B Q4_K_M (qwen_image) | qwen_image_2.1_vae | 1024² | 8 шагов euler, `ManualSigmas`, cfg 1 |
| Qwen-Image 2.1 | `image_qwen_image_2_1_t2i` | `qwen_image_2.1-Q4_0.gguf` (sd.cpp) | Qwen3-VL-8B Q4_K_M | qwen_image_2.1_vae | 1024² | 25 шагов euler/simple, cfg 1 |
| Qwen-Image | `image_qwen_image` | `Qwen_Image-Q3_K_M.gguf` | Qwen2.5-VL-7B Q4_K_M | qwen_image_vae; LoRA Qwen-Image-Lightning 8 шагов | 1328² | 8 шагов euler/simple, cfg 1, shift 3.1 |
| HunyuanVideo 1.5 | `video_hunyuan_video_1.5_720p_t2v` | `hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf` | Qwen2.5-VL-7B Q4_K_M + ByT5 glyph (`DualCLIPLoaderGGUF`) | hunyuanvideo15_vae; LoRA lightx2v 480p 4 шага | 848×480×61 | 4 шага euler/simple, cfg 1, shift 9 |

Модели других сьютов второго круга:

| Модель | Шаблон | Файлы | Параметры |
|---|---|---|---|
| Wan 2.2 T2V A14B (17a) | `video_wan2_2_14B_t2v` | high + low noise `Wan2.2-T2V-A14B-*-Q3_K_M.gguf`, UMT5 Q8_0, wan_2.1_vae, LoRA lightx2v 4 шага (high/low) | 640×640×33 (и ×81 — OOM у всех), 2 + 2 шага euler/simple, cfg 1 |
| LTX-2.5 полностью (16d) | `video_ltx2_5_t2v` | `LTX-2.5-Distilled-Q4_K_M.gguf`, видео- и аудио-VAE, апсемплер ×2; кондиционирование Gemma 4 от Next | 640×352 → 1280×704, 97 кадров, euler_ancestral; тайлы декода 256/32/32/8 |
| MiniMax H3 полный (14, 18b) | `video_minimax_h3_t2v` | `minimax_h3_fl2va_pruned-Q4_K.gguf`, Qwen3-VL-32B UD-Q2_K_XL, LoRA turbo 8 шагов | 864×480×124, 8 шагов res_multistep/simple, сид шаблона 757358688076805 |

## Параметры генерации основных моделей

Сьюты 00–15, 17–20.

| Модель | Шаблон | Энкодер / VAE | Параметры |
|---|---|---|---|
| Anima turbo v1.1 | `image_anima_base_v1` (режим turbo) | Qwen3 0.6B base (safetensors; в 03 — GGUF), qwen_image_vae | 1024² (и 512², 832×1216, 1344×768, 1536²), 8 шагов euler/simple, cfg 1, сиды 42 и 1234, промпты A1–A5 |
| Anima base v1.0 | `image_anima_base_v1` | то же; турбо-LoRA v0.2 в части заданий | 30 шагов, cfg 4 |
| Z-Image Turbo | `image_z_image_turbo` | Qwen3-4B (safetensors или GGUF), ae | 1024² (+ 2 разрешения), 8 шагов res_multistep/simple, cfg 1, shift 3, промпты Z1–Z4 |
| FLUX.1 schnell | `flux_schnell` | CLIP-L + T5 Q8_0/Q4_K_M (`DualCLIPLoaderGGUF`), ae | 1024², 4 шага euler/simple, cfg 1, промпты F1–F3 |
| Wan 2.2 TI2V 5B | пример ComfyUI для TI2V 5B | UMT5 Q8_0/Q4_K_M, wan2.2_vae | 832×480×33, 20 шагов uni_pc/simple, cfg 5, shift 8 |
| LTX-2.5 stage 1 | `video_ltx2_5_t2v` (первая стадия) | кондиционирование Gemma 4 12B Q5_K_M (07a), видео- и аудио-VAE | 640×352×97 + звук, 8 шагов euler_ancestral, `LTXVDualCFGGuider` cfg 1/1 |
| MiniMax H3 (сокращённый) | `video_minimax_h3_t2v` | кондиционирование Qwen3-VL-32B от Next | 608×352×22, 8 шагов res_multistep/simple, без LoRA |

## Синтетические кванты

Готовых IQ- и TQ-файлов для диффузионных моделей нет: `lcpp.patch` city96 (и такой же в Next) запрещает IQ для image-моделей. Поэтому все они собраны из `anima-turbo-v1.1.safetensors` (bf16):

1. `tools/convert.py` city96 → BF16-GGUF (`anima-turbo-v1.1-BF16-city96convert.gguf`; он же отдельно проверен как эталон пути загрузки).
2. llama.cpp `b3962` с `lcpp.patch` city96, из которого удалён запрет IQ → `llama-quantize`.

| Файлы | imatrix | Для чего |
|---|---|---|
| `Q2_K-city96tools` | нет | Q2_K, собранный инструментами city96 (в наборе vanes430 Q2_K нет) |
| `IQ4_XS`, `IQ4_NL`, `IQ3_M` (=IQ3_S), `IQ3_XXS` | нет | качество и скорость IQ в полной генерации |
| `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `TQ1_0`, `TQ2_0` | равномерная (IQ2 и ниже без imatrix не квантуются) | только распаковка: картинки — шум, потому что квантуются все слои без защиты чувствительных |

Пользовательский `anima-turbo-v1.1-Q4_K_M.gguf` автора Next побайтно совпадает с файлом vanes430.
