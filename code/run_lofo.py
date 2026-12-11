#!/usr/bin/env python3
"""Run Leave-One-m_H-Out experiments for two datasets and two regressors.

For every distinct Hellmann coefficient m_H, all windows with that value are
held out together. The model is fitted on all other m_H values and evaluated
on the held-out group. The fixed train/test values used in the baseline
experiments are NOT used here.

Models match the previous baseline pipeline:
* XGBoost: all concentration samples in each raw window + diameter_um +
  one-hot sensor_id.
* Linear regression: 15 engineered features + diameter_um + sensor_id,
  with StandardScaler and OneHotEncoder in a Pipeline.

Run from the project root (~/nir_ts):
    python code/run_lofo.py
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


FEATURE_COLUMNS = [
    "concentration_max",
    "concentration_min",
    "concentration_mean",
    "concentration_std",
    "concentration_median",
    "concentration_q25",
    "concentration_q75",
    "d1_max",
    "d1_min",
    "d1_mean",
    "d1_std",
    "d2_max",
    "d2_min",
    "d2_mean",
    "d2_std",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS + ["diameter_um"]
CATEGORICAL_COLUMNS = ["sensor_id"]
TARGET_COLUMN = "m_H"

EXPECTED_MH = {
    "dataset1": np.round(np.arange(0.08, 0.151, 0.01), 2),
    "dataset2": np.round(np.arange(0.16, 0.401, 0.01), 2),
}
EXPECTED_WINDOWS_PER_MH = 1288


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "LOFO по группам m_H: последовательно исключает все окна одного "
            "значения коэффициента Хеллмана"
        )
    )
    parser.add_argument(
        "--dataset1-raw", type=Path,
        default=Path("output/dataset1/raw_windows.csv"),
        help="Исходные окна датасета 1 для XGBoost",
    )
    parser.add_argument(
        "--dataset1-features", type=Path,
        default=Path("output/dataset1/feature_windows.csv"),
        help="Таблица признаков датасета 1 для линейной регрессии",
    )
    parser.add_argument(
        "--dataset2-raw", type=Path,
        default=Path("output/dataset2/raw_windows.csv"),
        help="Исходные окна датасета 2 для XGBoost",
    )
    parser.add_argument(
        "--dataset2-features", type=Path,
        default=Path("output/dataset2/feature_windows.csv"),
        help="Таблица признаков датасета 2 для линейной регрессии",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/results/lofo"),
        help="Каталог результатов; базовые результаты не перезаписываются",
    )
    parser.add_argument(
        "--expected-windows-per-mh", type=int, default=EXPECTED_WINDOWS_PER_MH,
        help="Ожидаемое число окон на один уровень m_H; 0 отключает проверку",
    )
    parser.add_argument(
        "--random-state", type=int, default=42,
        help="Фиксированное начальное состояние XGBoost (по умолчанию 42)",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="Число потоков XGBoost; -1 означает использовать все доступные",
    )
    parser.add_argument(
        "--allow-unexpected-mh", action="store_true",
        help="Разрешить набор значений m_H, отличный от ожидаемого",
    )
    return parser.parse_args()


def validate_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    expected_windows: int,
    allow_unexpected_mh: bool,
) -> np.ndarray:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"{dataset_name}: отсутствует целевой столбец '{TARGET_COLUMN}'")
    if df.empty:
        raise ValueError(f"{dataset_name}: таблица пустая")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").round(2)
    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"{dataset_name}: в столбце {TARGET_COLUMN} есть пропуски")

    observed = np.sort(df[TARGET_COLUMN].unique().astype(float))
    expected = EXPECTED_MH[dataset_name]
    if not allow_unexpected_mh and not np.array_equal(observed, expected):
        raise ValueError(
            f"{dataset_name}: найден набор m_H {observed.tolist()}, "
            f"ожидался {expected.tolist()}. Проверьте входной файл. "
            "Для намеренного запуска с другим набором укажите --allow-unexpected-mh."
        )

    counts = df.groupby(TARGET_COLUMN, dropna=False).size()
    if expected_windows > 0:
        wrong = counts[counts != expected_windows]
        if not wrong.empty:
            details = ", ".join(f"{mh:.2f}: {n}" for mh, n in wrong.items())
            warnings.warn(
                f"{dataset_name}: ожидалось {expected_windows} окон на уровень m_H; "
                f"отличаются: {details}",
                stacklevel=2,
            )

    if len(observed) < 2:
        raise ValueError(f"{dataset_name}: для LOFO нужно минимум два разных значения m_H")
    return observed


def validate_raw_feature_alignment(raw_df: pd.DataFrame, feature_df: pd.DataFrame, dataset_name: str) -> None:
    """Ensure the two representations refer to the same windows in the same order."""
    if len(raw_df) != len(feature_df):
        raise ValueError(
            f"{dataset_name}: число окон в raw ({len(raw_df)}) и feature "
            f"({len(feature_df)}) таблицах различается"
        )

    raw_mh = raw_df[TARGET_COLUMN].to_numpy(dtype=float)
    feature_mh = feature_df[TARGET_COLUMN].to_numpy(dtype=float)
    if not np.allclose(raw_mh, feature_mh, atol=1e-10, rtol=0):
        raise ValueError(
            f"{dataset_name}: последовательность значений m_H в raw_windows.csv "
            "и feature_windows.csv не совпадает. Нельзя гарантировать одинаковые группы."
        )

    identity_columns = ["source_file", "window_id"]
    present_raw = [c for c in identity_columns if c in raw_df.columns]
    present_feature = [c for c in identity_columns if c in feature_df.columns]
    if present_raw != present_feature:
        raise ValueError(
            f"{dataset_name}: идентификаторы окон в raw и feature представлены "
            "неодинаково. Проверьте наличие source_file и window_id в обоих файлах."
        )
    if present_raw:
        for column in present_raw:
            left = raw_df[column].astype(str).to_numpy()
            right = feature_df[column].astype(str).to_numpy()
            if not np.array_equal(left, right):
                raise ValueError(
                    f"{dataset_name}: порядок окон различается по столбцу {column}. "
                    "Синхронизируйте raw_windows.csv и feature_windows.csv."
                )


def get_concentration_columns(df: pd.DataFrame) -> list[str]:
    columns = [c for c in df.columns if c.startswith("concentration_")]
    try:
        columns = sorted(columns, key=lambda c: int(c.rsplit("_", 1)[-1]))
    except ValueError as exc:
        raise ValueError(
            "Названия столбцов концентрации должны иметь вид "
            "concentration_000, concentration_001, ..."
        ) from exc
    if not columns:
        raise ValueError("В raw_windows.csv не найдены столбцы concentration_XXX")
    return columns


def build_xgb_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {"diameter_um", "sensor_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В raw_windows.csv отсутствуют столбцы: {sorted(missing)}")

    concentration_columns = get_concentration_columns(df)
    X = df[concentration_columns + ["diameter_um"]].copy()
    sensor_dummies = pd.get_dummies(
        df["sensor_id"].astype(str), prefix="sensor", dtype=float
    )
    X = pd.concat(
        [X.reset_index(drop=True), sensor_dummies.reset_index(drop=True)], axis=1
    )
    X = X.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("В признаках XGBoost найдены NaN или бесконечные значения")
    return X


def build_lr_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            (
                "sensor",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regression", LinearRegression()),
        ]
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias": float(np.mean(errors)),
        "mean_prediction": float(np.mean(y_pred)),
        "prediction_std": float(np.std(y_pred, ddof=1)) if len(y_pred) > 1 else 0.0,
    }


def make_xgb_model(random_state: int, n_jobs: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def run_lofo(
    df: pd.DataFrame,
    X: pd.DataFrame,
    dataset_name: str,
    model_name: str,
    output_dir: Path,
    random_state: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run one complete Leave-One-m_H-Out loop for one dataset/model."""
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    mh_values = np.sort(np.unique(y))
    fold_rows: list[dict[str, Any]] = []
    prediction_parts: list[pd.DataFrame] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 76}\n{dataset_name.upper()} | {model_name}\n{'=' * 76}")
    print(f"Всего окон: {len(df):,}; уровней m_H: {len(mh_values)}")

    for fold_number, mh_value in enumerate(mh_values, start=1):
        test_mask = np.isclose(y, mh_value, atol=1e-10, rtol=0)
        train_mask = ~test_mask
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_train == 0 or n_test == 0:
            raise RuntimeError(
                f"{dataset_name}/{model_name}: пустая train/test группа для m_H={mh_value:.2f}"
            )

        X_train = X.loc[train_mask]
        X_test = X.loc[test_mask]
        y_train = y[train_mask]
        y_test = y[test_mask]

        if model_name == "xgboost":
            model = make_xgb_model(random_state=random_state, n_jobs=n_jobs)
        elif model_name == "linear_regression":
            model = build_lr_model()
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")

        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        metrics = regression_metrics(y_test, y_pred)

        fold_rows.append(
            {
                "fold": fold_number,
                "held_out_m_H": float(mh_value),
                "n_train": n_train,
                "n_test": n_test,
                **metrics,
                # При одном истинном значении m_H внутри фолда R² не определён.
                "R2_per_level": np.nan,
            }
        )

        part = pd.DataFrame(
            {
                "row_index": df.index[test_mask],
                "m_H_true": y_test,
                "m_H_pred": y_pred,
                "error": y_pred - y_test,
                "absolute_error": np.abs(y_pred - y_test),
                "fold": fold_number,
            }
        )
        for id_column in ("source_file", "window_id", "diameter_um", "sensor_id"):
            if id_column in df.columns:
                part[id_column] = df.loc[test_mask, id_column].to_numpy()
        prediction_parts.append(part)

        print(
            f"[{fold_number:02d}/{len(mh_values):02d}] исключён m_H={mh_value:.2f} | "
            f"train={n_train:,}, test={n_test:,} | "
            f"MAE={metrics['MAE']:.6f}, RMSE={metrics['RMSE']:.6f}, "
            f"bias={metrics['bias']:+.6f}"
        )

    metrics_by_mh = pd.DataFrame(fold_rows)
    predictions = (
        pd.concat(prediction_parts, ignore_index=True)
        .sort_values("row_index")
        .reset_index(drop=True)
    )

    # Every input row must be predicted exactly once in its held-out m_H group.
    if len(predictions) != len(df) or predictions["row_index"].duplicated().any():
        raise RuntimeError(
            "Внутренняя проверка LOFO не пройдена: OOF-предсказания неполные или дублируются"
        )

    metrics_by_mh.to_csv(
        output_dir / "metrics_by_mH.csv", index=False, float_format="%.10g"
    )
    predictions.to_csv(output_dir / "predictions_oof.csv", index=False)

    # Общие OOF-метрики рассчитываются по всем окнам, каждое из которых было
    # предсказано моделью, не обучавшейся на соответствующем m_H.
    y_all = predictions["m_H_true"].to_numpy(dtype=float)
    pred_all = predictions["m_H_pred"].to_numpy(dtype=float)
    overall = {
        "dataset": dataset_name,
        "model": model_name,
        "n_windows": len(predictions),
        "n_mH_levels": len(mh_values),
        "MAE_OOF": float(mean_absolute_error(y_all, pred_all)),
        "RMSE_OOF": float(np.sqrt(mean_squared_error(y_all, pred_all))),
        "R2_OOF": float(r2_score(y_all, pred_all)),
        "mean_bias_OOF": float(np.mean(pred_all - y_all)),
    }
    pd.DataFrame([overall]).to_csv(output_dir / "overall_metrics.csv", index=False)

    save_model_plots(metrics_by_mh, predictions, output_dir, dataset_name, model_name)
    print(
        f"ИТОГ OOF: MAE={overall['MAE_OOF']:.6f}, "
        f"RMSE={overall['RMSE_OOF']:.6f}, R²={overall['R2_OOF']:.6f}"
    )
    print(f"Файлы сохранены: {output_dir.resolve()}")
    return metrics_by_mh, overall


def save_model_plots(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
    model_name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(metrics["held_out_m_H"], metrics["MAE"], marker="o", linewidth=1.8)
    ax.set_xlabel(r"Исключённое значение коэффициента Хеллмана $m_H$")
    ax.set_ylabel("MAE")
    ax.set_title(f"LOFO: MAE по значениям m_H — {dataset_name}, {model_name}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "mae_by_mH.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        predictions["m_H_true"], predictions["m_H_pred"],
        alpha=0.22, s=12, edgecolors="none",
    )
    lower = float(min(predictions["m_H_true"].min(), predictions["m_H_pred"].min()))
    upper = float(max(predictions["m_H_true"].max(), predictions["m_H_pred"].max()))
    ax.plot([lower, upper], [lower, upper], "--", linewidth=1.4, label="Идеальное предсказание")
    ax.set_xlabel(r"Истинное значение $m_H$")
    ax.set_ylabel(r"Предсказанное значение $m_H$")
    ax.set_title(f"LOFO: предсказания — {dataset_name}, {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_true_oof.png", dpi=300)
    plt.close(fig)


def save_comparison_plot(
    dataset_name: str,
    xgb_metrics: pd.DataFrame,
    lr_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        xgb_metrics["held_out_m_H"], xgb_metrics["MAE"],
        marker="o", linewidth=1.8, label="XGBoost",
    )
    ax.plot(
        lr_metrics["held_out_m_H"], lr_metrics["MAE"],
        marker="s", linewidth=1.8, label="Линейная регрессия",
    )
    ax.set_xlabel(r"Исключённое значение коэффициента Хеллмана $m_H$")
    ax.set_ylabel("MAE")
    ax.set_title(f"Сравнение моделей LOFO — {dataset_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def run_dataset(
    dataset_name: str,
    raw_path: Path,
    features_path: Path,
    output_root: Path,
    expected_windows: int,
    allow_unexpected_mh: bool,
    random_state: int,
    n_jobs: int,
) -> list[dict[str, Any]]:
    if not raw_path.exists():
        raise FileNotFoundError(f"Не найден файл исходных окон: {raw_path}")
    if not features_path.exists():
        raise FileNotFoundError(f"Не найден файл признаков: {features_path}")

    raw_df = pd.read_csv(raw_path)
    feature_df = pd.read_csv(features_path)

    raw_levels = validate_dataset(raw_df, dataset_name, expected_windows, allow_unexpected_mh)
    feature_levels = validate_dataset(feature_df, dataset_name, expected_windows, allow_unexpected_mh)
    if not np.array_equal(raw_levels, feature_levels):
        raise ValueError(
            f"{dataset_name}: наборы m_H в raw_windows.csv и feature_windows.csv не совпадают"
        )
    validate_raw_feature_alignment(raw_df, feature_df, dataset_name)

    xgb_X = build_xgb_features(raw_df)

    required_lr = [TARGET_COLUMN, "source_file", "window_id"] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    missing_lr = [column for column in required_lr if column not in feature_df.columns]
    if missing_lr:
        raise ValueError(
            f"{features_path}: отсутствуют столбцы для линейной регрессии: {missing_lr}"
        )
    lr_X = feature_df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    lr_X["sensor_id"] = lr_X["sensor_id"].astype(str)
    for column in NUMERIC_COLUMNS:
        lr_X[column] = pd.to_numeric(lr_X[column], errors="raise")
    if not np.isfinite(lr_X[NUMERIC_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("В признаках линейной регрессии найдены NaN или бесконечные значения")

    print(f"\nДанные {dataset_name}: {len(raw_df):,} окон")
    print("Число окон по каждому m_H:")
    print(raw_df.groupby(TARGET_COLUMN).size().to_string())

    ds_output = output_root / dataset_name
    xgb_metrics, xgb_overall = run_lofo(
        raw_df, xgb_X, dataset_name, "xgboost", ds_output / "xgboost", random_state, n_jobs
    )
    lr_metrics, lr_overall = run_lofo(
        feature_df, lr_X, dataset_name, "linear_regression", ds_output / "linear_regression",
        random_state, n_jobs,
    )
    save_comparison_plot(
        dataset_name,
        xgb_metrics,
        lr_metrics,
        ds_output / "mae_comparison.png",
    )
    return [xgb_overall, lr_overall]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_overall: list[dict[str, Any]] = []
    for dataset_name, raw_path, features_path in [
        ("dataset1", args.dataset1_raw, args.dataset1_features),
        ("dataset2", args.dataset2_raw, args.dataset2_features),
    ]:
        all_overall.extend(
            run_dataset(
                dataset_name=dataset_name,
                raw_path=raw_path,
                features_path=features_path,
                output_root=args.output_dir,
                expected_windows=args.expected_windows_per_mh,
                allow_unexpected_mh=args.allow_unexpected_mh,
                random_state=args.random_state,
                n_jobs=args.n_jobs,
            )
        )

    comparison = pd.DataFrame(all_overall)
    comparison.to_csv(args.output_dir / "overall_comparison.csv", index=False)

    print("\n" + "=" * 76)
    print("ОБЩЕЕ СРАВНЕНИЕ LOFO")
    print("=" * 76)
    print(comparison.round(6).to_string(index=False))
    print(f"\nВсе результаты сохранены в: {args.output_dir.resolve()}")
    print("Базовые результаты не перезаписывались.")


if __name__ == "__main__":
    main()
