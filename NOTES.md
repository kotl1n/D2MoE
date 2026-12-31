# Журнал ночной работы и план

Задание: всю ночь работать над технологией (MoE без дообучения, минимальные потери, много мелких экспертов,
скорость), регулярно коммитить и пушить. Если GPU-нода упадёт, работать в своём контейнере на небольших
похожих моделях. Тесты на ПК пользователя запрещены. Токен и адрес ноды не коммитить.

Напоминание раз в час настроено (scheduled task `trig_01PZ5pi8bZg7ApHha5ZVHkHx`); после 14:00 UTC
29.12.2026 подвести итог и выключить его.

## Что сделано (по порядку)

1. Muse 30B на GPU-ноде: 6 экспертов по 3B, блоки по 64, отдельные нейроны; байесовский роутер с каскадом
   (KL 0.163 → 0.101 при 60%), дешёвый роутер, SWE-bench на 16 из 25 задач. Нода умерла около 04:52 UTC,
   всё важное скопировано (`results/muse/`, `results/swebench/`).
2. Дальше всё в своём контейнере на Qwen3-0.6B и SmolLM2-360M: локальные базисы (KL −17..−25%), затем
   «up сначала» (KL в 3–5 раз меньше прежнего лучшего, повторилось на двух моделях). Это теперь основной метод
   и роутер по умолчанию в `d2moe/convert.py` и `d2moe/run.py`.
3. Движок `engine/neuronffn.cpp` умеет «up сначала» в int8: ×1.8 к плотному fp16 при 50% нейронов.

4. **Muse-Glimmer-1.5-30B `upfirst` + 2-bit fill + LiveCodeBench v6 (FP8) на RTX PRO 6000 Blackwell (29.12.2026):**
   - Исправлен OOM в `d2moe/blocks.py`: `quantize_columns_int8` хранит копию `down` в `int8 + scale` (экономия **20.7 ГБ** VRAM на 52 слоях), `U`/`DtU`/`P` в `w_dtype`. Добавлена поддержка мультимодальных моделей и GGUF LoRA в `d2moe/convert.py` и `d2moe/run.py`, кэширование калибровки и резюм в `server/muse_all.py`.
   - `adaptive-upfirst` (BF16, ранг 64, запас 25%, 2-bit fill): **51.4%** → KL **0.0065**, MMLU **82.5**, GSM8K **100**, ARC **95.0** (оригинал: 82.6 / 100 / 94.7); **26.1%** → KL **0.0331**, MMLU **80.4**, GSM8K **100**, ARC **96.0**.
   - Коддинг **LiveCodeBench v6** (60 задач 2025 г., per-channel FP8 E4M3FN): `dense-fp8` **56.7% (34/60)** vs `upfirst-50-fp8` (51.6% активных, 0.80× трафика) **63.3% (38/60)** (`KL к BF16 = 0.0106`).
   - Скорость: Muse Dense BF16 **21.8 tok/s** (факт `generate()`), Triton `upfirst-50` FP8 **40.5 tok/s** прогноз / **44.2 tok/s** по BW (против Dense FP8 **37.8 tok/s**). Узкое место Triton `upfirst` — `fill2` (`0.119 мс/слой`).
   - CPU AVX-512 (`engine/neuronffn.cpp`, 4T): `upfirst` all-INT8 35% = **8.25 мс** (2.20× к FP16, 1.07× к dense INT8).
   - Построен 4-панельный график `results/muse/glimmer_vs_qwen4_comparison.png` (Muse Dense vs Muse MoE `upfirst` vs открытые данные Qwen4-35B-A3B).

5. **D2MoE Native v2 (`AfmoeForCausalLM`, zero-fork) — физика разреженности L20 и полновесная дистилляция 31.06B (RTX PRO 6000 Blackwell, 31.12.2026):**
   - Исправлен VRAM OOM в `AfmoePatch.__enter__` (выгрузка dense MLP на CPU перед переносом MoE на GPU) и добавлен потоковый zero-OOM экспорт шардов (`_StreamingShardWriter`, пик CPU RAM `< 5 ГБ`) в `d2moe/export_standard_moe.py`.
   - **Точная физика слоя L20 (`8,192` held-out токенов, `Muse-Glimmer-1.5-30B-Uncensored`):**
     - Dense **FP8 E4M3** (100%): `L20 MSE = 0.00075` → по всей модели **`KL = 0.00255`, `top1 = 97.91%`, `PPL = 6.06` (`1.002×` к BF16 `6.05`)**.
     - Dense **INT4 g32** (100%): `L20 MSE = 0.01140`.
     - **Понейронный оракул top-50% (`upfirst-50`)**: `L20 MSE = 0.01082` (лучше INT4!).
     - **Любой нативный блочный MoE (`Afmoe`/`Qwen3MoE`) при ≤50% активных**, даже при `E → ∞` (`8-NN` оракульный роутер в `X`-пространстве): **`L20 MSE = 0.09121`** (`121×` выше FP8!).
   - **D2MoE-v2-k1 (`d2moe/fullweight_afmoe.py`):** 100% нативная `afmoe.cpp` + `Q4_K_M`/`Q8_0` 256-выровненная архитектура (`L_dense = 4`, `S = 4352`, `E = 5`, `k = 1`, `d_exp = 4352`, активных `43.59%` на MoE / `47.93%` в среднем по 52 слоям, `w_1 = 1.0` точно):
     - Phase A (последовательный 48-слойный Proximal Ridge): `50.1s`, `avg_mse: 0.1315 → 0.0638`.
     - Phase B (**31.06B полновесных параметров** на 1 GPU через `FusedAdafactorSR` с IEEE-754 BF16 Stochastic Rounding, `1.95M` свежих неповторяющихся токенов, `exact afmoe.cpp no-softcap`): `val_KL` упал с `0.8409 → 0.4253` (лучшее на `step 800`, `top1 = 77.44%`, `PPL = 9.96`, `Code = 0.176`, `Math = 0.184`, `RU = 0.584`, `EN = 0.757`; финал `step 953: val_KL = 0.4338`) — на **17% лучше по KL**, чем прежний 50% `q50_128_3c` (`0.5117`), без переобучения и с `k = 1` вместо `k = 40`.
     - Подтверждён закон масштабирования Minitron/Chinchilla (`KL ~ D^-0.11`): и 583M LoRA, и 31.06B Full-Weight идут по одной кривой; выход нативный блочный MoE из dense 30B к качеству FP8 (`KL < 0.03`) требует `10B–50B` токенов дообучения (кластерный бюджет Minitron), а на 1 GPU качество уровня FP8 при ≤50% активных достижимо только понейронным `upfirst-50` (`L20 MSE = 0.0108`).

## Идеи в очереди

- Оптимизировать Triton/CUDA-ядро `fill2` (сейчас 45% времени sparse FFN `upfirst` на Blackwell) и `axpy4_int2` в `engine/neuronffn.cpp`.
- Прогнать LiveCodeBench v6 с `max_new_tokens=8192` и SWE-bench Verified (25 задач) для `upfirst-50-fp8`.
- Полный Triton-рантайм `upfirst` для реального end-to-end `generate()` на GPU (без маскирования).
- Попробовать 4-bit/2-bit комбинированное сжатие `gate`/`up` при `active=0.35`.

## Где что лежит вне репозитория

`/tmp/claude-0/s/814821739078/scratchpad/`: venv `tv` (torch CPU), `sw4` (swebench), скрипты `e/*.py`,
артефакты `qwen_mix.d2moe.pt`, `smol_mix.d2moe.pt`. Модели в `/home/user/models`, данные в `/home/user/data`.
