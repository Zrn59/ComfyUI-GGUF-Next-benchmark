# Проверка и воспроизведение

[English](../REPRODUCE.md) · **Русский**

[← К оглавлению](README.md)

Всё, на чём построен отчёт, лежит в этом пакете: воркфлоу каждого задания, сырые выходы (PNG, латенты, видео), тайминги и память каждого шага, логи серверов, код стенда, таблицы анализа. Ни одно утверждение не нужно принимать на веру: его можно проверить по данным пакета (уровни 1–3 ниже, без GPU и без моделей) или запустить заново (уровень 4).

- [Структура пакета](#структура-пакета)
- [Уровень 1. Целостность данных](#уровень-1-целостность-данных)
- [Уровень 2. Главное утверждение: Next == city96](#уровень-2-главное-утверждение-next--city96)
- [Уровень 3. Числа из отчёта](#уровень-3-числа-из-отчёта)
- [Уровень 4. Повторить прогон](#уровень-4-повторить-прогон)
- [Как найти данные за любой строкой отчёта](#как-найти-данные-за-любой-строкой-отчёта)
- [Сравнить новый форк](#сравнить-новый-форк)
- [Проверить исправления на своей установке Next](#проверить-исправления-на-своей-установке-next)

## Структура пакета

```
README.md, METHODOLOGY.md, MODELS.md, SUITES.md, RESULTS.md, ISSUES.md, CLAIMS.md, REPRODUCE.md, LICENSE.md
ru/                           эти же документы на русском
models.tsv                    все 119 файлов моделей: размер, sha256, источник, сьюты
patches/                      два патча к Next (git am)
CHECKSUMS.sha256              sha256 каждого файла пакета
verify/                       скрипты проверки (только stdlib + Pillow)
  verify_outputs.py           уровень 1: выходы против sha256 из result.json, воркфлоу против job.json, CHECKSUMS
  verify_claims.py            уровень 2: Next против city96 по пикселям и тензорам, пересчёт 268/269 и 91/91
  verify_numbers.py           уровень 3: каждое число из «Ключевых цифр» README из result.json
  verify_tables.py            уровень 3: каждая ячейка таблиц скорости, памяти, микробенчмарка RESULTS
  verify_quality.py           уровень 3: таблицы качества (PSNR заново по пикселям)
  verify_forks.py             уровень 2: утверждения о форках, детерминизме, HDD
  run_all.sh                  все проверки разом
  fetch_data.sh               докачивает бинарные выходы с Hugging Face в клон GitHub
workflows/<сьют>/<группа>/<задание>.json
                              API-воркфлоу каждого из 2482 заданий, ровно то, что ушло в ComfyUI
                              (открывается в ComfyUI: перетащить файл в окно)
workflows/INDEX.tsv           одна строка на задание: пак, SHA, окружение, флаги, env, статус, время, пути
harness/                      код стенда, которым всё запускалось и анализировалось
  config.json                 паки (репозиторий + SHA), окружения, версии ComfyUI — пути машины теста
  workflows.py                построение воркфлоу по официальным шаблонам
  make_suites.py, suites/     генерация и сами наборы заданий (41 сьют)
  run_suite.py                запуск: сервер на группу, вытеснение page cache, HTTP API, мониторинг
  helper_nodes/               вспомогательные узлы стенда (кондиционирование и латенты в файл и из файла)
  metrics.py, condload.py     метрики и загрузка сохранённого кондиционирования
  analyze.py, analyze_hdd.py, analyze2.py, microbench_dequant.py
  chain*.sh, run_all.sh       порядок, в котором сьюты реально запускались
data/
  runs/<сьют>/<группа>/group.json                 окружение, пак, флаги группы
  runs/<сьют>/<группа>/server.log, monitor.csv    полный лог ComfyUI и мониторинг раз в 250 мс
  runs/<сьют>/<группа>/<задание>/job.json         API-воркфлоу + параметры + SHA пака и ComfyUI + флаги + env
  runs/<сьют>/<группа>/<задание>/result.json      статус, ошибка, время каждого шага, пики памяти, sha256 выходов
  runs/<сьют>/<группа>/outputs/<задание>/         PNG, .latent (как их сохранил ComfyUI)
  runs/<сьют>/_run_suite.py, _workflows.py        снимок кода стенда на момент запуска сьюта
  runs/<сьют>/_old_*, runs_archive/               прогоны с ошибками стенда (см. ISSUES.md), в анализе не участвуют
  runs/metadata.jsonl                             строка на каждый PNG для Dataset Viewer на Hugging Face
  condcache/                  кондиционирование энкодеров по пакам (.pt), латенты MiniMax
  reports/                    таблицы анализа: jobs.csv, compare_*.csv, hdd.md|json, s16_20.md|json, s20d_enc.json,
                              microbench/, pytest_next_E*.xml
  pytest_next/                прогоны pytest Next (E1, E2, E1 + патч 0001)
  videos/                     MP4 со звуком (LTX-2.5, MiniMax H3, Wan, HunyuanVideo 1.5)
  envs/                       pip freeze и версии каждого окружения
  manifests/                  sha256 и источники моделей первого круга
```

Файлов моделей в пакете нет: это около 400 ГБ чужих весов. Вместо них в [MODELS.md](MODELS.md) и `models.tsv` для каждого файла указаны источник и sha256.

В логах и `job.json` встречаются абсолютные пути машины теста (`/mnt/nvme-data/gguf-bench/…`, `/home/<user>/gguf-bench-venvs/…`). Они оставлены как есть, потому что это и есть запись прогона.

## Уровень 1. Целостность данных

```bash
python3 verify/verify_outputs.py              # секунды
python3 verify/verify_outputs.py --checksums  # плюс sha256 всех ~6 ГБ пакета
```

**Что проверяется.**
- `run_suite.py` записывает sha256 каждого выходного файла в `result.json` сразу после завершения задания. Скрипт заново считает sha256 всех 4674 выходов и сверяет с записью. Так видно, что ни одна картинка и ни один латент не подменены после прогона.
- Каждый файл в `workflows/` совпадает с API-воркфлоу в `job.json`.

Ожидаемый вывод:

```
result.json checked: 2478; output files checked: 4674; workflows checked: 2482
OK
```

## Уровень 2. Главное утверждение: Next == city96

```bash
pip install pillow
python3 verify/verify_claims.py           # сводка по сьютам, ~25 с
python3 verify/verify_claims.py --list    # каждая пара с вердиктом
```

Скрипт не пользуется ни отчётом, ни кодом анализа стенда:
- берёт группу Next и группу city96 с одинаковым суффиксом в одном сьюте (`next__r1` ↔ `city96__r1`, `next_h` ↔ `city96_h`, …) и одно и то же задание;
- PNG сравнивает по пикселям (метаданные PNG не учитываются: там встроенный воркфлоу с именами узлов пака);
- `.latent` сравнивает по сырым байтам каждого тензора, собственным парсером safetensors.

Ожидаемый итог:

```
== Round 1 (suites 01-11): Next vs city96
TOTAL                           268    286    268 / 269
== Round 2 (suites 16-20): Next vs city96
TOTAL                            91    110     91 / 91
```

Все 18 расхождений первого круга, кроме одного, — IQ1/IQ2/IQ3. Исключение — Z-Image Q8_0 Z4, оно не воспроизвелось ([ISSUES N6](ISSUES.md#n6-единичное-невоспроизводимое-расхождение)). Все 19 расхождений второго круга — IQ1/IQ2/IQ3 ([почему](RESULTS.md#12-почему-расходятся-iq1iq2iq3)). Скрипт печатает имя каждого расходящегося задания.

## Уровень 3. Числа из отчёта

```bash
python3 verify/verify_numbers.py
```

```bash
python3 verify/verify_tables.py     # каждая ячейка таблиц скорости, памяти и микробенчмарка RESULTS (541 проверка)
python3 verify/verify_quality.py    # PSNR против bf16 заново по пикселям, SSIM/LPIPS из таблиц анализа (97 проверок)
python3 verify/verify_forks.py      # утверждения о форках, детерминизме, HDD == NVMe (41 утверждение)
bash verify/run_all.sh              # все проверки разом
```

- `verify_numbers.py` пересчитывает из `result.json` каждое число таблицы «Ключевые цифры» в [README](README.md#ключевые-цифры) и печатает рядом значение из отчёта и ✓/✗.
- `verify_tables.py` и `verify_quality.py` делают то же для таблиц [RESULTS.md](RESULTS.md). Номер раздела стоит у каждой проверки. Вердикт `ok` означает, что значение совпадает с напечатанным после округления до той же точности.
- Определения (тёплый шаг, полное время, сэмплинг, ГиБ) — в [методике](METHODOLOGY.md#метрики).

Все остальные таблицы [RESULTS.md](RESULTS.md) построены скриптами анализа из `harness/`, и их можно пересобрать из данных пакета в отдельную папку, а потом сравнить с поставленными в `data/reports/`:

```bash
# нужен venv с pandas, numpy, torch (CPU достаточно), lpips, scikit-image, pillow, safetensors
cd harness
export GGUF_BENCH_ROOT=$PWD/../data GGUF_BENCH_REPORTS=/tmp/regen LPIPS_DEVICE=cpu
python analyze_hdd.py                          # -> /tmp/regen/hdd.md|json      (секунды)
python analyze2.py                             # -> /tmp/regen/s16_20.md|json   (LPIPS на CPU, десятки минут)
python analyze.py collect                      # -> /tmp/regen/jobs.csv
python analyze.py compare 01_anima_quality     # -> /tmp/regen/compare_01_anima_quality.csv, и так для каждого сьюта
diff /tmp/regen/hdd.md ../data/reports/hdd.md
```

Проверено при сборке пакета 28.11.2026:
- `hdd.md` пересобирается из пакета байт в байт;
- `jobs.csv` совпадает с исходным во всех 1776 строках первого круга до последнего знака (статус, полное время, сэмплинг, шаги); в пакете лежит полная версия на все 2482 задания;
- `s16_20.md|json` пересобраны из пакета и совпали с прежними. Новое в них только сравнение энкодеров 20d, которое прежняя версия `analyze2.py` теряла из-за ошибки ([ISSUES, ошибка стенда 7](ISSUES.md#ошибки-стенда-и-как-они-исправлены)).

В копиях скриптов анализа в пакете изменено только одно: откуда читать данные и куда писать таблицы (`GGUF_BENCH_ROOT`, `GGUF_BENCH_REPORTS`, строки помечены `# package:`). По умолчанию они работают как на машине теста.

## Уровень 4. Повторить прогон

Для этого нужны GPU, модели из [MODELS.md](MODELS.md) (сверить по sha256), клоны паков на коммитах из [методики](METHODOLOGY.md#паки-что-сравнивалось) и ComfyUI `63be2f9b` (v0.42.1).

1. Поправить пути в `harness/config.json`: `bench_root`, `models_root`, `comfy_src`, `venv` каждого окружения. Версии библиотек для venv — в `data/envs/*.freeze.txt`.
2. Положить клоны паков в `<bench_root>/src/<src из config.json>`.
3. Запустить сьют или его часть:

```bash
cd harness
python run_suite.py suites/02_anima_speed.json                                    # весь сьют; задания с result.json пропускаются
python run_suite.py suites/02_anima_speed.json --only-groups city96__r0 next__r0 --force
python run_suite.py suites/16a_models.json --only-jobs qwen_image_p1_s42 --force
```

`run_suite.py` сам создаёт каталог ComfyUI на пару (окружение, пак) с одним паком в `custom_nodes`, вытесняет модели из page cache, поднимает сервер и отправляет воркфлоу. Группы сьюта 17c сами запускают сервер внутри cgroup: в группе задан `cmd_prefix` = `systemd-run --user --scope -p MemoryMax=8G [-p MemorySwapMax=0]`.

Можно и без стенда: открыть нужный файл из `workflows/` в своём ComfyUI с тем же паком и теми же моделями. Сид в воркфлоу зафиксирован. При тех же версиях torch и ComfyUI картинка Next и city96 должна совпасть с `data/runs/…/outputs/` побитово. При других версиях она изменится одинаково у обоих паков ([почему](RESULTS.md#шумовой-порог)).

## Как найти данные за любой строкой отчёта

1. В заголовке раздела RESULTS указан сьют, например «(сьют 17b)». В [SUITES.md](SUITES.md) — что в нём запускалось.
2. `workflows/INDEX.tsv` — все задания сьюта: группа (пак + вариант), статус, полное время, путь к воркфлоу и к `result.json`.
3. `data/runs/<сьют>/<группа>/<задание>/result.json` — время каждого шага (`sampler.steps_s`), пики памяти (`mem`), ошибка с трейсбеком, если задание упало.
4. `data/runs/<сьют>/<группа>/outputs/<задание>/` — сама картинка или латент; `server.log` — что писал ComfyUI (в том числе строки Next про политику mmap).

Пример: «шесть смен моделей: city96 707 с, Next 495 с» — это сумма `wall_s` шести `result.json` в `data/runs/17b_switch/city96/` и `data/runs/17b_switch/next/`.

## Сравнить новый форк

1. Добавить пак в `harness/config.json`: `src` (каталог клона), `sha`, `dirname`, `repo`; если имена узлов отличаются — `node_map`.
2. Добавить id пака в группы нужных сьютов в `make_suites.py` и перегенерировать `suites/`.
3. `python run_suite.py suites/<сьют>.json --only-groups <новый пак>…`. Задания, сиды и порядок те же, так что результат сразу сравним с данными пакета, в том числе через `verify/verify_claims.py`.

## Проверить исправления на своей установке Next

```bash
cd ComfyUI/custom_nodes/ComfyUI-GGUF-Next
git checkout -b bench-fixes 29360ec
git am /path/to/patches/0001-mmap-policy-copy-to-RAM-on-slow-disk.patch
git am /path/to/patches/0002-tekken-default_num_special_tokens.patch
```

- **0001:** положить GGUF-модель больше свободной RAM на HDD или USB-диск. В логе не должно быть строки `keeping it memory-mapped`, шаг должен идти с той же скоростью, что с NVMe.
- **0002:** воркфлоу `workflows/20f_tekken_fix/next_tk__ernie_turbo/ernie_turbo_p1_s42.json` или шаблон `image_ernie_image_turbo` с `Ministral-3-3B-Base-2512.Q8_0.gguf` в `CLIPLoader (GGUF)`.
- **Ideogram 4 и Qwen-Image 2.1 на 4 ГБ:** запускать ComfyUI с `--reserve-vram 1` (воркфлоу в `workflows/20f_tekken_fix/next_rv__*`).
