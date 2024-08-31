# Mushroom classification

[Data / Данные](https://www.kaggle.com/competitions/playground-series-s4e8/data)

Can categorical splits improve classification? / Помогают ли разбиения по категориям?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · MCC 0.982997

The selected pair averages two boosting models. Candidates were compared at 0.5 before tuning the threshold to 0.52 on validation. On holdout, 469 poisonous examples were labeled edible. This synthetic benchmark must never guide food safety decisions.

Выбрано среднее двух моделей бустинга. Сравнение проводилось с порогом 0,5, затем на валидации выбрали 0,52. На отложенной части 469 ядовитых образцов получили метку съедобных. Модель на синтетических данных нельзя использовать для определения съедобности грибов.

A uniform sample of 500,000 rows is split into 320,000 training, 80,000 validation and 100,000 holdout rows. Single-feature probes use smoothed rates. Category maps are learned on each fitting split. Final training uses the same 500,000 rows, followed by batch prediction across the entire test file.

Случайная выборка из 500 000 строк разделена на 320 000 для обучения, 80 000 для выбора и 100 000 для проверки. Отдельные признаки проверяются сглаженными частотами. Категории определяются заново на каждом обучающем наборе. Финальное обучение использует все 500 000 строк выборки, затем прогноз строится для полного теста.

| Validation / Валидация | MCC |
| --- | ---: |
| prior | 0.000000 |
| only_cap-diameter | 0.158047 |
| only_cap-shape | 0.031174 |
| only_cap-surface | 0.174289 |
| only_cap-color | 0.204971 |
| only_does-bruise-or-bleed | 0.000000 |
| only_gill-attachment | 0.213868 |
| only_gill-spacing | 0.109612 |
| only_gill-color | 0.185050 |
| only_stem-height | 0.145641 |
| only_stem-width | 0.253756 |
| only_stem-root | 0.088751 |
| only_stem-surface | 0.105158 |
| only_stem-color | 0.236003 |
| only_veil-type | 0.000000 |
| only_veil-color | 0.107651 |
| only_has-ring | 0.000000 |
| only_ring-type | 0.102435 |
| only_spore-print-color | 0.031435 |
| only_habitat | 0.102445 |
| only_season | 0.147015 |
| logit | 0.360681 |
| tree4 | 0.495947 |
| tree9 | 0.907669 |
| tree16 | 0.968901 |
| extra | 0.981145 |
| small | 0.849592 |
| medium | 0.976967 |
| wide | 0.980515 |
| cat | 0.980870 |
| l2 | 0.981097 |
| slow | 0.982353 |
| pair | 0.982710 |
| three | 0.982482 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
