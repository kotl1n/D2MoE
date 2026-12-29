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

## Идеи в очереди

- Оптимизировать Triton/CUDA-ядро `fill2` (сейчас 45% времени sparse FFN `upfirst` на Blackwell) и `axpy4_int2` в `engine/neuronffn.cpp`.
- Прогнать LiveCodeBench v6 с `max_new_tokens=8192` и SWE-bench Verified (25 задач) для `upfirst-50-fp8`.
- Полный Triton-рантайм `upfirst` для реального end-to-end `generate()` на GPU (без маскирования).
- Попробовать 4-bit/2-bit комбинированное сжатие `gate`/`up` при `active=0.35`.

## Где что лежит вне репозитория

`/tmp/claude-0/s/814821739078/scratchpad/`: venv `tv` (torch CPU), `sw4` (swebench), скрипты `e/*.py`,
артефакты `qwen_mix.d2moe.pt`, `smol_mix.d2moe.pt`. Модели в `/home/user/models`, данные в `/home/user/data`.
