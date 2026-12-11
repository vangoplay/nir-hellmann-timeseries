#!/usr/bin/env python3
"""Correlation-aware SHAP for the baseline LinearRegression feature pipeline.

The model preprocessing and fixed train/test split reproduce code/train_lr.py.
SHAP uses LinearExplainer with an Impute masker, i.e. correlation-dependent
attributions. This is preferable to the independent masker when descriptive
statistics of the same concentration window are strongly correlated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = [
    "concentration_max", "concentration_min", "concentration_mean",
    "concentration_std", "concentration_median", "concentration_q25",
    "concentration_q75", "d1_max", "d1_min", "d1_mean", "d1_std",
    "d2_max", "d2_min", "d2_mean", "d2_std",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS + ["diameter_um"]
CATEGORICAL_COLUMNS = ["sensor_id"]
TARGET_COLUMN = "m_H"

TEST_MH = {
    "dataset1": [0.08, 0.14],
    "dataset2": [0.18, 0.25, 0.33, 0.35, 0.37],
}

FEATURE_LABELS = {
    "concentration_max": "Максимум концентрации",
    "concentration_min": "Минимум концентрации",
    "concentration_mean": "Среднее концентрации",
    "concentration_std": "Стандартное отклонение концентрации",
    "concentration_median": "Медиана концентрации",
    "concentration_q25": "Первый квартиль концентрации",
    "concentration_q75": "Третий квартиль концентрации",
    "d1_max": "Максимум первой производной",
    "d1_min": "Минимум первой производной",
    "d1_mean": "Среднее первой производной",
    "d1_std": "Стандартное отклонение первой производной",
    "d2_max": "Максимум второй производной",
    "d2_min": "Минимум второй производной",
    "d2_mean": "Среднее второй производной",
    "d2_std": "Стандартное отклонение второй производной",
    "diameter_um": "Диаметр частиц, мкм",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Корреляционно-зависимый SHAP-анализ линейной регрессии"
    )
    parser.add_argument("--dataset", choices=["both", "dataset1", "dataset2"], default="both")
    parser.add_argument(
        "--dataset1-features", type=Path,
        default=Path("output/dataset1/feature_windows.csv"),
    )
    parser.add_argument(
        "--dataset2-features", type=Path,
        default=Path("output/dataset2/feature_windows.csv"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("output/results/shap_linear_regression_correlated"),
    )
    parser.add_argument("--max-explain-samples", type=int, default=2000)
    parser.add_argument("--background-samples", type=int, default=1000)
    parser.add_argument(
        "--shap-nsamples", type=int, default=2000,
        help="Число выборок для оценки преобразования SHAP с учётом корреляций",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-display", type=int, default=20)
    return parser.parse_args()


def make_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            ("sensor", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ])


def stratified_indices(y: pd.Series, max_samples: int, random_state: int) -> np.ndarray:
    groups = {float(v): np.asarray(idx) for v, idx in y.groupby(y).groups.items()}
    levels = sorted(groups)
    if len(y) <= max_samples:
        return np.asarray(y.index, dtype=int)

    rng = np.random.default_rng(random_state)
    base_quota = max_samples // len(levels)
    remainder = max_samples % len(levels)
    selected: list[int] = []
    for i, level in enumerate(levels):
        quota = base_quota + (1 if i < remainder else 0)
        candidates = groups[level]
        take = min(quota, len(candidates))
        selected.extend(rng.choice(candidates, size=take, replace=False).tolist())

    if len(selected) < max_samples:
        remaining = np.setdiff1d(np.asarray(y.index), np.asarray(selected), assume_unique=False)
        extra = min(max_samples - len(selected), len(remaining))
        if extra:
            selected.extend(rng.choice(remaining, size=extra, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=int)


def translated_feature_name(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("sensor_id_"):
        return f"Индикатор датчика {name.rsplit('_', 1)[1]}"
    raise ValueError(f"Не удалось перевести название входного признака: {name}")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def run_one(dataset_name: str, csv_path: Path, args: argparse.Namespace) -> None:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Не найден файл признаков {dataset_name}: {csv_path}")

    df = pd.read_csv(csv_path)
    required = [TARGET_COLUMN, *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name}: отсутствуют столбцы {missing}")
    if df.empty:
        raise ValueError(f"{dataset_name}: таблица признаков пустая")

    for col in [TARGET_COLUMN, *NUMERIC_COLUMNS]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df[required].isna().any().any():
        raise ValueError(f"{dataset_name}: в целевой переменной или признаках есть пропуски")

    target = df[TARGET_COLUMN].astype(float)
    test_levels = TEST_MH[dataset_name]
    absent = sorted(set(test_levels) - set(target.unique()))
    if absent:
        raise ValueError(f"{dataset_name}: отсутствуют тестовые уровни m_H {absent}")

    test_mask = target.isin(test_levels)
    if test_mask.all() or (~test_mask).all():
        raise ValueError(f"{dataset_name}: обучающая или тестовая часть пуста")

    X = df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    X["sensor_id"] = X["sensor_id"].astype(str)
    y = target
    X_train, X_test = X.loc[~test_mask].copy(), X.loc[test_mask].copy()
    y_train, y_test = y.loc[~test_mask].copy(), y.loc[test_mask].copy()

    # Refit the exact baseline train_lr.py pipeline and holdout.
    pipeline = make_model()
    pipeline.fit(X_train, y_train)
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regression"]

    X_train_trans = np.asarray(preprocessor.transform(X_train), dtype=float)
    X_test_trans_all = np.asarray(preprocessor.transform(X_test), dtype=float)
    transformed_names = list(preprocessor.get_feature_names_out())
    raw_feature_names = [
        *NUMERIC_COLUMNS,
        *[f"sensor_id_{v}" for v in preprocessor.named_transformers_["sensor"].categories_[0]],
    ]
    if len(transformed_names) != len(raw_feature_names):
        raise RuntimeError("Число преобразованных признаков не совпало с ожидаемым")

    explain_idx = stratified_indices(y_test, args.max_explain_samples, args.random_state)
    pos_by_index = {idx: pos for pos, idx in enumerate(X_test.index.to_numpy())}
    explain_pos = np.asarray([pos_by_index[int(i)] for i in explain_idx], dtype=int)
    X_explain_trans = X_test_trans_all[explain_pos]
    y_explain = y_test.loc[explain_idx].to_numpy(dtype=float)

    # Keep original units for point colours and Russian feature labels.
    X_explain_original_numeric = X_test.loc[explain_idx, NUMERIC_COLUMNS].reset_index(drop=True)
    sensor_encoder = preprocessor.named_transformers_["sensor"]
    sensor_encoded = sensor_encoder.transform(X_test.loc[explain_idx, CATEGORICAL_COLUMNS])
    if hasattr(sensor_encoded, "toarray"):
        sensor_encoded = sensor_encoded.toarray()
    sensor_names = raw_feature_names[len(NUMERIC_COLUMNS):]
    X_display = pd.concat(
        [X_explain_original_numeric,
         pd.DataFrame(sensor_encoded, columns=sensor_names)],
        axis=1,
    )
    X_display.columns = [translated_feature_name(c) for c in raw_feature_names]

    rng = np.random.default_rng(args.random_state)
    n_bg = min(args.background_samples, len(X_train_trans))
    if n_bg < 2:
        raise ValueError("Для корреляционно-зависимого SHAP нужно минимум две фоновые строки")
    bg_idx = rng.choice(len(X_train_trans), size=n_bg, replace=False)
    background = X_train_trans[bg_idx]

    # Impute masker accounts for correlations between the descriptive statistics.
    # This avoids independently mixing highly related mean/median/quartile features.
    np.random.seed(args.random_state)
    masker = shap.maskers.Impute(background, method="linear")
    explainer = shap.LinearExplainer(
        regressor,
        masker,
        nsamples=args.shap_nsamples,
    )
    shap_values = explainer.shap_values(X_explain_trans)
    if isinstance(shap_values, list):
        if len(shap_values) != 1:
            raise RuntimeError(f"Ожидался один выход, получено: {len(shap_values)}")
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.shape != X_explain_trans.shape:
        raise RuntimeError(
            f"Неожиданная форма SHAP {shap_values.shape}; ожидалась {X_explain_trans.shape}"
        )

    predictions = pipeline.predict(X_test.loc[explain_idx])
    expected_value = np.asarray(explainer.expected_value).reshape(-1)
    if expected_value.size != 1:
        raise RuntimeError("Ожидалось одно базовое значение SHAP")
    base_value = float(expected_value[0])
    reconstructed = base_value + shap_values.sum(axis=1)
    additivity_mae = float(np.mean(np.abs(reconstructed - predictions)))
    additivity_max = float(np.max(np.abs(reconstructed - predictions)))

    full_test_predictions = pipeline.predict(X_test)
    full_metrics = regression_metrics(y_test.to_numpy(dtype=float), full_test_predictions)
    explained_metrics = regression_metrics(y_explain, predictions)

    out = args.output_dir / dataset_name / "linear_regression"
    out.mkdir(parents=True, exist_ok=True)

    importance = pd.DataFrame({
        "feature": X_display.columns,
        "mean_abs_shap": np.mean(np.abs(shap_values), axis=0),
        "mean_shap": np.mean(shap_values, axis=0),
        "std_shap": np.std(shap_values, axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(out / "shap_global_importance.csv", index=False, float_format="%.10g")

    shap_table = pd.DataFrame(shap_values, columns=[f"SHAP: {c}" for c in X_display.columns])
    shap_table.insert(0, "Предсказанное m_H", predictions)
    shap_table.insert(0, "Истинное m_H", y_explain)
    shap_table.insert(0, "Базовое значение", base_value)
    shap_table.to_csv(out / "shap_values_test.csv", index=False, float_format="%.10g")

    explained = X_display.copy()
    explained.insert(0, "Истинное m_H", y_explain)
    explained.insert(1, "Предсказанное m_H", predictions)
    explained.to_csv(out / "explained_test_samples.csv", index=False, float_format="%.10g")

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_display, plot_type="bar", max_display=args.max_display,
        show=False, color="#4779A8", rng=np.random.default_rng(args.random_state),
    )
    fig = plt.gcf()
    ax = fig.axes[0]
    dataset_label = "набор данных 1" if dataset_name == "dataset1" else "набор данных 2"
    ax.set_title(f"Глобальная важность признаков линейной регрессии — {dataset_label}", pad=14)
    ax.set_xlabel("Среднее абсолютное значение SHAP (вклад в прогноз m_H)")
    fig.tight_layout()
    fig.savefig(out / "shap_summary_bar_ru.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    plt.figure(figsize=(11, 9))
    shap.summary_plot(
        shap_values, X_display, max_display=args.max_display,
        show=False, color_bar=True, color_bar_label="Значение признака",
        rng=np.random.default_rng(args.random_state),
    )
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("SHAP-значение (вклад в прогноз m_H)")
    ax.set_title(f"Распределение SHAP-вкладов линейной регрессии — {dataset_label}", pad=14)
    for colorbar_ax in fig.axes[1:]:
        colorbar_ax.set_ylabel("Значение признака")
        colorbar_ax.set_yticks([0, 1])
        colorbar_ax.set_yticklabels(["Низкое", "Высокое"])
    fig.tight_layout()
    fig.savefig(out / "shap_summary_beeswarm_ru.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    config = {
        "dataset": dataset_name,
        "input_csv": str(csv_path),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_explained": int(len(X_explain_trans)),
        "test_mH_values": test_levels,
        "n_model_inputs_after_one_hot": int(X_explain_trans.shape[1]),
        "n_logical_inputs_before_one_hot": 17,
        "explainer": "shap.LinearExplainer",
        "masker": "shap.maskers.Impute(method=linear)",
        "feature_dependence": "correlation_dependent",
        "background_rows": int(n_bg),
        "shap_nsamples": int(args.shap_nsamples),
        "random_state": int(args.random_state),
        "shap_version": shap.__version__,
        "full_test_metrics": full_metrics,
        "explained_sample_metrics": explained_metrics,
        "shap_additivity_mean_absolute_error": additivity_mae,
        "shap_additivity_max_absolute_error": additivity_max,
    }
    with (out / "shap_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"\n[{dataset_name}] корреляционно-зависимый SHAP завершён")
    print(f"Строк: {len(df)}; обучение: {len(X_train)}; тест: {len(X_test)}; объяснено: {len(X_explain_trans)}")
    print(f"MAE/RMSE/R2 на полном тесте: {full_metrics}")
    print(f"Проверка аддитивности: mean abs error={additivity_mae:.3e}, max abs error={additivity_max:.3e}")
    print("ТОП-10 по среднему абсолютному SHAP:")
    print(importance.head(10).to_string(index=False))
    print(f"Результаты: {out.resolve()}")


def main() -> None:
    args = parse_args()
    if min(args.max_explain_samples, args.background_samples, args.shap_nsamples, args.max_display) < 1:
        raise ValueError("Параметры количества выборок и отображаемых признаков должны быть положительными")
    selected = ["dataset1", "dataset2"] if args.dataset == "both" else [args.dataset]
    paths = {
        "dataset1": args.dataset1_features,
        "dataset2": args.dataset2_features,
    }
    for name in selected:
        run_one(name, paths[name], args)
    print("\nКорреляционно-зависимый SHAP завершён для всех выбранных наборов.")


if __name__ == "__main__":
    main()
