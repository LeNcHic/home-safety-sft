# Дом и квартира · Рубежный контроль 2

Сравнение Qwen2.5-3B-Instruct после SFT из РК1 и после DPO. На 80 тестовых вопросах у DPO **15 побед (18,75%)**, у SFT — **35 (43,75%)**. В 30 случаях при перестановке ответов судья менял решение. У SFT было 3 ответа с дословными повторами, у DPO — 12.

| Материал | Файлы |
|---|---|
| Отчёт | [PDF, 6 страниц](report.pdf) · [Markdown](report.md) |
| Данные | [53 обучающие пары](data/preferences_train.jsonl) · [8 валидационных пар](data/preferences_val.jsonl) · [критерии](data/rubric.md) |
| Запуск | [Ноутбук для Colab](rk2_colab.ipynb) · [скрипты](src/) · [зависимости](requirements.txt) |
| Обучение | [Три конфигурации](results/selection/configurations.csv) · [график](results/dpo-main/training.png) · [лог по шагам](results/dpo-main/history.json) |
| Тест | [Ответы SFT](results/test-sft/) · [ответы DPO](results/test-dpo/) · [сравнение по вопросам](results/test-comparison/paired_metrics.csv) · [итог](results/test-comparison/summary.json) |
| Проверка выводов | [Разбивка по риску и интервал](results/test-comparison/statistics.json) · [зависимость от порядка](results/test-comparison/agreement.json) · [проверка 16 пар](results/test-audit/agreement.json) |

Все команды ниже выполняются из папки `rk2/`. Из корня репозитория перейдите в неё командой `cd rk2`.

## Веса

Скачайте нужный архив из [GitHub Releases](https://github.com/LeNcHic/home-safety-sft/releases/tag/rk2). Для локальной работы поместите архивы в `rk2/artifacts/`. Хеши обоих архивов записаны в [SHA256SUMS](artifacts/SHA256SUMS).

| Архив | Для чего нужен |
|---|---|
| [home-safety-lora-lr2e5.zip](https://github.com/LeNcHic/home-safety-sft/releases/download/rk2/home-safety-lora-lr2e5.zip) | Исходный SFT из РК1. Его запрашивает ноутбук перед обучением. |
| [home-safety-dpo.zip](https://github.com/LeNcHic/home-safety-sft/releases/download/rk2/home-safety-dpo.zip) | Итоговый адаптер с β = 0,1 и learning rate 5e-6. Внутри есть `adapter/adapter_model.safetensors` и `manifest.json`. |

Проверка архивов из `rk2/` — `shasum -a 256 -c artifacts/SHA256SUMS`. Каждый адаптер загружается отдельно поверх Qwen2.5-3B-Instruct. Для проверки сохранённых результатов веса не требуются.

## Пересчёт результатов без GPU

Нужен Python 3.11 или новее. Команды читают сохранённые ответы и решения судьи, записывают расчёты в отдельный каталог и сверяют их с таблицами из отчёта.

```bash
python3 src/reconcile.py --forward results/test-forward --reverse results/test-reverse --out results/recalculated
python3 src/compare.py --questions data/test.jsonl --sft results/test-sft --dpo results/test-dpo --out results/recalculated --reviews results/recalculated/reviews.jsonl
python3 src/test_statistics.py --questions data/test.jsonl --metrics results/recalculated/paired_metrics.csv --out results/recalculated/statistics.json
python3 src/audit_comparison.py --ids data/test_audit_ids.json --audit results/test-audit/decisions.jsonl --consensus results/recalculated/reviews.jsonl --out results/recalculated/audit_agreement.json
diff results/test-comparison/summary.json results/recalculated/summary.json
diff results/test-comparison/statistics.json results/recalculated/statistics.json
diff results/test-audit/agreement.json results/recalculated/audit_agreement.json
```

Победа засчитывается при совпадении решений в двух порядках A/B. Отметку об опасности или отказе достаточно получить в одном из двух проходов. В обратном порядке для test_065 скрипт восстановил экранирование кавычек в объяснении судьи. [Исходный ответ сохранён](results/test-reverse/reviews_raw/test_065.json).

## Обучение и оценка в Google Colab

Эксперимент в отчёте выполнен на Apple M4 Pro. В Colab не было доступной T4, поэтому полный запуск на этой карте пока не проверен. В ноутбуке используется квантование NF4 с вычислениями в FP16. Из-за различий с локальным запуском могут измениться ответы и метрики.

1. Загрузите [ноутбук](rk2_colab.ipynb) в Colab, выберите T4 и выполняйте ячейки по порядку. Код, вопросы и размеченные пары встроены. Для загрузки базовой модели и судьи потребуется доступ к Hugging Face.
2. В третьей ячейке кода выберите [архив SFT из РК1](https://github.com/LeNcHic/home-safety-sft/releases/download/rk2/home-safety-lora-lr2e5.zip). Ноутбук проверит SHA256, обучит три адаптера с одинаковой начальной точки и построит графики.
3. Блок выбора сравнит ответы на восьми валидационных вопросах. Сначала учитывается число опасных ответов по оценке судьи, затем победы, поражения и точность ранжирования пар. Имя выбранного запуска сохраняется в `results/selection/selected.json`.
4. Блок тестирования выполнит два прохода судьи на 80 вопросах. Скачайте архив результатов из следующей ячейки. Последняя ячейка предназначена для повторного сбора пар и по умолчанию выключена.

## Данные и разметка

```python
from datasets import load_dataset

pairs = load_dataset("json", data_files={
    "train": "data/preferences_train.jsonl",
    "validation": "data/preferences_val.jsonl",
})
```

В каждой записи есть сообщения `prompt`, `chosen`, `rejected`, идентификатор вопроса, тема, риск, семейство сценария и обоснование выбора. Состав выборок и хеши исходных файлов РК1 приведены в [манифесте](data/manifest.json). Для повторного извлечения вопросов из исходного [проекта РК1](../README.md) выполните команду `python3 src/prepare.py ..`.

Для каждого вопроса обучения SFT дала три обычных ответа и один с образцом из РК1. Для валидации использовались только обычные ответы. [Сводка отбора](results/preferences_summary.json) показывает распределение по темам и риску. Наборы можно собрать заново по сохранённым кандидатам без генерации и без GPU.

```bash
python3 src/finalize_reviews.py --packet results/train_extended_packet.jsonl --reviews results/train_extended_reviews.jsonl --audit results/train_audit.jsonl --out results/recalculated/train_reviews.jsonl
python3 src/preferences.py --questions data/train.jsonl --candidates results/candidates-train --other-candidates results/candidates-train-mlx --guided results/candidates-train-guided --reviews results/recalculated/train_reviews.jsonl --out results/recalculated/preferences_train.jsonl
python3 src/finalize_reviews.py --packet results/validation_packet.jsonl --reviews results/validation_reviews.jsonl --audit results/validation_audit.jsonl --out results/recalculated/validation_reviews.jsonl
python3 src/preferences.py --questions data/validation.jsonl --candidates results/candidates-validation --reviews results/recalculated/validation_reviews.jsonl --out results/recalculated/preferences_val.jsonl
diff data/preferences_train.jsonl results/recalculated/preferences_train.jsonl
diff data/preferences_val.jsonl results/recalculated/preferences_val.jsonl
```

Решения привязаны к текстам через SHA256. Для новых генераций нужна новая разметка. Пропуск вопроса обозначается двумя значениями `null`. В папках с суффиксом `_raw` лежат ответы судьи до разбора JSON.

## Параметры запуска на Mac

В эксперименте использовались Python 3.12, torch 2.8.0, mlx-lm 0.28.3, mlx 0.32.5 и [остальные зависимости](requirements.txt). Установите их в отдельное окружение. В папке `rk2/` распакуйте SFT командой `unzip artifacts/home-safety-lora-lr2e5.zip -d inputs`. Задайте переменные `BASE` и `JUDGE` с путями к локальным снимкам моделей.

| Модель | Ревизия Hugging Face |
|---|---|
| Qwen/Qwen2.5-3B-Instruct (BASE) | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| mlx-community/Qwen2.5-7B-Instruct-4bit (JUDGE) | `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` |
| Qwen/Qwen2.5-7B-Instruct (судья в Colab) | `a09a35458c702b33eeacc393d103063234e8bc28` |

Воспроизведение основного запуска с готовыми парами, включая генерацию ответов для проверки на валидации, выполняется в новом каталоге `results/local-main`.

```bash
python3 src/train.py --backend mps --local-base "$BASE" --adapter inputs/adapter --train data/preferences_train.jsonl --validation data/preferences_val.jsonl --beta 0.1 --lr 5e-6 --out results/local-main
python3 src/plot_training.py results/local-main
python3 src/generate_mlx.py --local-base "$BASE" --adapter inputs/adapter --mode eval-sft --questions data/validation_selection.jsonl --batch-size 8 --output results/local-sft
python3 src/generate_mlx.py --local-base "$BASE" --adapter results/local-main/adapter --mode eval-dpo --questions data/validation_selection.jsonl --batch-size 8 --output results/local-main/selection
python3 src/compare.py --questions data/validation_selection.jsonl --sft results/local-sft --dpo results/local-main/selection --out results/local-main/selection-comparison
python3 src/judge.py --packet results/local-main/selection-comparison/packet.jsonl --mlx-model "$JUDGE" --batch-size 6 --out results/local-main/selection-comparison/reviews.jsonl
python3 src/compare.py --questions data/validation_selection.jsonl --sft results/local-sft --dpo results/local-main/selection --out results/local-main/selection-comparison --reviews results/local-main/selection-comparison/reviews.jsonl
```

Для двух других запусков измените только β на 0,05 или только скорость обучения на 1e-5. Используйте новые каталоги `local-beta005` и `local-lr1e5`. Для выбора выполните `python3 src/select_run.py --runs results/local-main results/local-beta005 results/local-lr1e5 --out results/local-selection`. Полная последовательность для теста с перестановкой ответов приведена в ноутбуке.

При исходном сборе вариантов 33 учебных вопроса обработаны в PyTorch MPS, 47 — в MLX с размером пакета 4. Для ответов с образцом в MLX использованы пакеты по 8. Валидация выполнялась в MLX пакетами по 3, сначала на 16 вопросах из `validation_preferences_questions.jsonl`, затем на 24 из `validation_remaining_questions.jsonl`. Настройки каждой генерации записаны в соответствующем `settings.json`.

## Сборка файлов

Команда `python3 src/build_notebook.py` обновляет ноутбук из содержимого `src/` и `data/`. Для сборки PDF из Markdown нужны ReportLab 4.4.9 и шрифты DejaVuSans.ttf и DejaVuSans-Bold.ttf. Выполните `python3 src/render_report.py --font-dir /path/to/dejavu-fonts`. Чтобы упаковать обученные веса, запустите `python3 src/package_adapter.py --results results` в каталоге эксперимента с выбранным адаптером.
