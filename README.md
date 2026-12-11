# Определение коэффициента Хеллмана по временным рядам

Исходный код вычислительных экспериментов для научно-исследовательской работы «Анализ временных рядов средствами машинного обучения».

В проекте сравниваются два регрессионных подхода к оценке коэффициента Хеллмана `m_H`:

- XGBoost по исходным фрагментам временных рядов массовой плотности пылевой примеси;
- линейная регрессия по статистическим характеристикам фрагментов и численным производным.

В репозитории размещены скрипты обработки данных и проведения экспериментов, описанных в отчёте. Исходные результаты численной модели (`Post*.txt`), сформированные CSV-таблицы, промежуточные модели и большие файлы результатов не включены. Эти данные необходимо получить отдельно и разместить в локальной папке `data/`.

## Состав репозитория

```text
code/
  build_all_data.py                       # сегментация Post-файлов и извлечение признаков
  train_gb.py                             # базовая модель XGBoost
  train_lr.py                             # базовая линейная регрессия
  run_sensor_diameter_combinations.py     # общие функции перебора датчиков и диаметров
  run_sensor_diameter_control.py          # контролируемое сравнение 1–4 датчиков
  plot_sensor_diameter_control.py         # четыре графика MAE в зависимости от диаметра
  run_lofo.py                             # исключение целого уровня m_H
  run_leave_one_feature_out_lr.py         # исключение признаков линейной регрессии
  run_leave_one_source_out.py             # исключение исходного временного ряда
  run_noise_source_holdout.py              # проверка устойчивости к шуму
  run_pearson_full_matrix.py               # полные матрицы корреляции Пирсона
  run_shap_linear_regression_correlated.py # корреляционно-зависимый SHAP-анализ

requirements.txt                           # зависимости Python
docs/
  EXPERIMENTS_MAP.md                        # соответствие скриптов разделам отчёта
  REPORT_REPOSITORY_SECTION.tex             # LaTeX-фрагмент о Git-репозитории
  PUSH_TO_GITHUB.md                         # инструкция публикации в GitHub
```

`run_sensor_diameter_combinations.py` содержит функции, импортируемые контролируемым экспериментом `run_sensor_diameter_control.py`.

## Требования

- Python 3.10 или новее;
- pip;
- исходные текстовые файлы расчётов `Post*.txt`.

Основные библиотеки перечислены в `requirements.txt`: NumPy, pandas, Matplotlib, scikit-learn, XGBoost, SHAP и joblib.

## Установка

В Linux, WSL или терминале macOS из корневой папки репозитория выполните:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

В Windows PowerShell активация окружения выполняется командой:

```powershell
.venv\Scripts\Activate.ps1
```

## Подготовка исходных данных

Скрипт `code/build_all_data.py` ожидает файлы `Post*.txt` с двумя столбцами, разделёнными пробелами или табуляцией: время (с) и массовая плотность пылевой примеси. Метаданные определяются по структуре каталогов: папка уровня коэффициента `m_H`, затем папка диаметра частиц в мкм, затем файлы `Post0.txt`–`Post3.txt`. При наличии рядом с `Post*.txt` файла `env_props.conf` его параметры сохраняются как метаданные.

Пример структуры (папки и файлы данных в репозиторий не добавляются):

```text
data/
  dataset1/
    0.08/
      2.5/
        env_props.conf
        Post0.txt
        Post1.txt
      7.5/
        ...
    0.09/
      ...
  dataset2/
    0.16/
      2.5/
        env_props.conf
        Post0.txt
        ...
```

Сформируйте два набора данных отдельно:

```bash
python code/build_all_data.py data/dataset1 --output-dir output/dataset1
python code/build_all_data.py data/dataset2 --output-dir output/dataset2
```

Для каждого набора создаются `raw_windows.csv` и `feature_windows.csv`. По умолчанию формируются окна длиной 50 отсчётов, временной шаг внутри окна 0,1 с, сдвиг соседних окон 2,5 с. В CSV имя столбцов `concentration_...` сохранено в программной схеме данных; в физической постановке работы значения соответствуют массовой плотности `rho`.

## Запуск базовых моделей

Для Dataset 1 тестовые значения `m_H`: `0.08` и `0.14`. Для Dataset 2: `0.18`, `0.25`, `0.33`, `0.35` и `0.37`.

```bash
# XGBoost, Dataset 1
python code/train_gb.py output/dataset1/raw_windows.csv \
  --test-mh 0.08 0.14 \
  --output-dir output/results/baseline/dataset1_xgboost

# Линейная регрессия, Dataset 1
python code/train_lr.py output/dataset1/feature_windows.csv \
  --test-mh 0.08 0.14 \
  --output-dir output/results/baseline/dataset1_linear_regression
```

Для Dataset 2 используйте соответствующие CSV и тестовые значения: `--test-mh 0.18 0.25 0.33 0.35 0.37`.

## Запуск основных экспериментов отчёта

Команды ниже запускаются из корневого каталога репозитория. Большинство скриптов по умолчанию читает `output/dataset1/` и `output/dataset2/`.

```bash
# Сравнение количества датчиков при одинаковом размере выборки
python code/run_sensor_diameter_control.py \
  --dataset both --model both \
  --min-sensors 1 --max-sensors 4 \
  --repeats 5 --xgb-estimators 300 --n-jobs -1 \
  --output-dir output/results/control_equal_n_5repeats

# Последовательное исключение уровня m_H (LOFO)
python code/run_lofo.py

# Исключение исходного временного ряда
python code/run_leave_one_source_out.py --dataset both --model both

# Устойчивость к шуму измерений
python code/run_noise_source_holdout.py

# Полные матрицы корреляции Пирсона
python code/run_pearson_full_matrix.py

# Корреляционно-зависимый SHAP-анализ линейной регрессии
python code/run_shap_linear_regression_correlated.py --dataset both
```

Исключение отдельных признаков линейной регрессии выполняется отдельно для каждого набора:

```bash
python code/run_leave_one_feature_out_lr.py \
  output/dataset1/feature_windows.csv \
  --test-mh 0.08 0.14 \
  --output-dir output/results/leave_one_feature_out/dataset1

python code/run_leave_one_feature_out_lr.py \
  output/dataset2/feature_windows.csv \
  --test-mh 0.18 0.25 0.33 0.35 0.37 \
  --output-dir output/results/leave_one_feature_out/dataset2
```

Скрипт `run_sensor_diameter_control.py` выполняет несколько повторов и сохраняет результаты в SQLite и CSV. Полный эксперимент может занимать значительное время. Перед полным запуском параметры можно посмотреть командой `python code/run_sensor_diameter_control.py --help`. Четыре графика зависимости MAE от диаметра для Dataset 1/2 и линейной регрессии/XGBoost строятся командой `python code/plot_sensor_diameter_control.py output/results/control_equal_n_5repeats/control_all_results.csv`.

## Воспроизводимость и версия

Версия исходного кода, соответствующая отчёту, фиксируется Git-тегом `v1.0.0`. После публикации репозитория этот тег будет доступен по адресу:

`https://github.com/vangoplay/nir-hellmann-timeseries/tree/v1.0.0`

Точные параметры запусков, состав входных данных и результаты экспериментов следует сохранять отдельно от репозитория. Скрипты создают результаты в локальной папке `output/`, которая исключена из Git через `.gitignore`.

## Ограничения

Репозиторий содержит обработку подготовленных файлов численной модели и скрипты машинного обучения, но не включает исходный решатель атмосферного переноса, сами расчётные файлы `Post*.txt` или внешние данные. Поэтому воспроизведение начинается с получения соответствующих исходных расчётных файлов. Значения и описание параметров физической модели должны сверяться с документацией используемой версии решателя.
