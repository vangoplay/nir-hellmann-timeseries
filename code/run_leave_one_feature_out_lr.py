#!/usr/bin/env python3
"""Leave-One-Feature-Out experiment for the existing linear-regression pipeline.

The script reproduces the feature set and preprocessing from code/train_lr.py:
- 15 extracted time-series statistics/derivative features;
- diameter_um, scaled with StandardScaler;
- sensor_id, encoded with OneHotEncoder as one logical feature group.

For each run, one logical input feature is removed, the pipeline is refitted on
exactly the same training rows, and evaluated on the same held-out m_H levels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import joblib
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
LOGICAL_FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
TARGET_COLUMN = "m_H"


# Human-readable plot labels. Any feature not listed here is displayed as-is.
FEATURE_LABELS = {
    "concentration_max": "Максимум концентрации",
    "concentration_min": "Минимум концентрации",
    "concentration_mean": "Средняя концентрация",
    "concentration_std": "Стандартное отклонение концентрации",
    "concentration_median": "Медиана концентрации",
    "concentration_q25": "Квантиль концентрации 0.25",
    "concentration_q75": "Квантиль концентрации 0.75",
    "d1_max": "Максимум первой производной",
    "d1_min": "Минимум первой производной",
    "d1_mean": "Среднее первой производной",
    "d1_std": "Стандартное отклонение первой производной",
    "d2_max": "Максимум второй производной",
    "d2_min": "Минимум второй производной",
    "d2_mean": "Среднее второй производной",
    "d2_std": "Стандартное отклонение второй производной",
    "diameter_um": "Диаметр частиц",
    "sensor_id": "Идентификатор датчика",
}


def make_model(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    """Build the same preprocessing + LinearRegression pipeline as train_lr.py."""
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", StandardScaler(), numeric_columns))
    if categorical_columns:
        transformers.append(
            ("sensor", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
        )
    if not transformers:
        raise ValueError("После исключения признака не осталось входных признаков.")

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regression", LinearRegression()),
        ]
    )


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def calculate_metrics_by_mh(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dropped_feature: str,
) -> list[dict[str, float | int | str]]:
    frame = pd.DataFrame({"m_H_true": y_true, "m_H_pred": y_pred})
    frame["absolute_error"] = (frame["m_H_pred"] - frame["m_H_true"]).abs()
    frame["squared_error"] = (frame["m_H_pred"] - frame["m_H_true"]) ** 2

    rows: list[dict[str, float | int | str]] = []
    for mh, group in frame.groupby("m_H_true", sort=True):
        rows.append(
            {
                "dropped_feature": dropped_feature,
                "m_H": float(mh),
                "n_test": int(len(group)),
                "MAE": float(group["absolute_error"].mean()),
                "RMSE": float(np.sqrt(group["squared_error"].mean())),
                "bias": float((group["m_H_pred"] - group["m_H_true"]).mean()),
                "mean_prediction": float(group["m_H_pred"].mean()),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Leave-One-Feature-Out для линейной регрессии. "
            "Повторяет признаки и предобработку из code/train_lr.py."
        )
    )
    parser.add_argument("input_csv", type=Path, help="Путь к feature_windows.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--test-mh",
        type=float,
        nargs="+",
        required=True,
        help="Значения m_H, оставляемые для тестирования (как в базовом train_lr.py)",
    )
    parser.add_argument(
        "--save-baseline-model",
        action="store_true",
        help="Дополнительно сохранить обученную базовую модель в joblib",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(f"Не найден входной файл: {args.input_csv}")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    required = [TARGET_COLUMN, "source_file", "window_id"] + LOGICAL_FEATURES
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"В таблице отсутствуют обязательные столбцы: {missing}")

    # The target is never included among input features. Metadata columns are
    # intentionally excluded, matching code/train_lr.py.
    if TARGET_COLUMN in LOGICAL_FEATURES:
        raise RuntimeError("Ошибка конфигурации: целевая переменная попала во входные признаки.")

    test_mh = sorted(set(float(value) for value in args.test_mh))
    mh_values = df[TARGET_COLUMN].astype(float)
    available_mh = set(mh_values.unique())
    missing_mh = sorted(set(test_mh) - available_mh)
    if missing_mh:
        raise ValueError(f"В данных отсутствуют тестовые значения m_H: {missing_mh}")

    # Use precisely the same row-level holdout rule as the baseline training script.
    test_mask = mh_values.isin(test_mh)
    train_df = df.loc[~test_mask].copy()
    test_df = df.loc[test_mask].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Обучающая или тестовая выборка пуста.")

    # Ensure every feature used by a run is present and non-missing. Silent row
    # dropping would change the previously established train/test sample sizes.
    used_columns = LOGICAL_FEATURES
    missing_values = df[used_columns].isna().sum()
    missing_values = missing_values[missing_values > 0]
    if not missing_values.empty:
        raise ValueError(
            "Обнаружены пропуски во входных признаках; скрипт не удаляет строки "
            "автоматически, чтобы не менять состав выборок:\n"
            + missing_values.to_string()
        )

    X_train_all = train_df[LOGICAL_FEATURES].copy()
    X_test_all = test_df[LOGICAL_FEATURES].copy()
    X_train_all["sensor_id"] = X_train_all["sensor_id"].astype(str)
    X_test_all["sensor_id"] = X_test_all["sensor_id"].astype(str)
    y_train = train_df[TARGET_COLUMN].astype(float).to_numpy()
    y_test = test_df[TARGET_COLUMN].astype(float).to_numpy()

    print("=" * 78)
    print("LEAVE-ONE-FEATURE-OUT | LINEAR REGRESSION")
    print("=" * 78)
    print(f"Входной файл: {args.input_csv}")
    print(f"Всего окон: {len(df):,}")
    print(f"Обучающих окон: {len(train_df):,}")
    print(f"Тестовых окон: {len(test_df):,}")
    print(f"Тестовые значения m_H: {test_mh}")
    print(f"Число логических входных признаков: {len(LOGICAL_FEATURES)}")
    print("sensor_id рассматривается как один категориальный признак (группа One-Hot).")

    metric_rows: list[dict[str, float | int | str]] = []
    prediction_frames: list[pd.DataFrame] = []
    by_mh_rows: list[dict[str, float | int | str]] = []

    # Baseline: all 17 logical input features.
    baseline_model = make_model(NUMERIC_COLUMNS.copy(), CATEGORICAL_COLUMNS.copy())
    print("\n[BASELINE] Обучение со всеми признаками...")
    baseline_model.fit(X_train_all, y_train)
    baseline_pred = baseline_model.predict(X_test_all)
    baseline_metrics = calculate_metrics(y_test, baseline_pred)
    metric_rows.append(
        {
            "run": "baseline",
            "dropped_feature": "none",
            "n_features_remaining": len(LOGICAL_FEATURES),
            "n_train": len(train_df),
            "n_test": len(test_df),
            **baseline_metrics,
            "delta_MAE": 0.0,
            "delta_RMSE": 0.0,
            "delta_R2": 0.0,
        }
    )
    print(
        f"Baseline: MAE={baseline_metrics['MAE']:.6f}, "
        f"RMSE={baseline_metrics['RMSE']:.6f}, R2={baseline_metrics['R2']:.6f}"
    )

    base_predictions = pd.DataFrame(
        {
            "run": "baseline",
            "dropped_feature": "none",
            "m_H_true": y_test,
            "m_H_pred": baseline_pred,
            "error": baseline_pred - y_test,
            "source_file": test_df["source_file"].to_numpy(),
            "window_id": test_df["window_id"].to_numpy(),
        }
    )
    prediction_frames.append(base_predictions)
    by_mh_rows.extend(calculate_metrics_by_mh(y_test, baseline_pred, "none"))

    # One independent refit for each feature removed.
    for index, dropped_feature in enumerate(LOGICAL_FEATURES, start=1):
        numeric_columns = [c for c in NUMERIC_COLUMNS if c != dropped_feature]
        categorical_columns = [c for c in CATEGORICAL_COLUMNS if c != dropped_feature]
        remaining_features = numeric_columns + categorical_columns

        print(f"\n[{index:02d}/{len(LOGICAL_FEATURES)}] Исключаем {dropped_feature}...")
        model = make_model(numeric_columns, categorical_columns)
        X_train = X_train_all[remaining_features].copy()
        X_test = X_test_all[remaining_features].copy()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)

        delta_mae = metrics["MAE"] - baseline_metrics["MAE"]
        delta_rmse = metrics["RMSE"] - baseline_metrics["RMSE"]
        delta_r2 = metrics["R2"] - baseline_metrics["R2"]

        metric_rows.append(
            {
                "run": "leave_one_feature_out",
                "dropped_feature": dropped_feature,
                "n_features_remaining": len(remaining_features),
                "n_train": len(train_df),
                "n_test": len(test_df),
                **metrics,
                "delta_MAE": delta_mae,
                "delta_RMSE": delta_rmse,
                "delta_R2": delta_r2,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "run": "leave_one_feature_out",
                    "dropped_feature": dropped_feature,
                    "m_H_true": y_test,
                    "m_H_pred": predictions,
                    "error": predictions - y_test,
                    "source_file": test_df["source_file"].to_numpy(),
                    "window_id": test_df["window_id"].to_numpy(),
                }
            )
        )
        by_mh_rows.extend(calculate_metrics_by_mh(y_test, predictions, dropped_feature))

        direction = "ошибка выросла" if delta_mae > 0 else "ошибка снизилась/не изменилась"
        print(
            f"MAE={metrics['MAE']:.6f} (Δ={delta_mae:+.6f}), "
            f"RMSE={metrics['RMSE']:.6f} (Δ={delta_rmse:+.6f}), "
            f"R2={metrics['R2']:.6f} (Δ={delta_r2:+.6f}); {direction}"
        )

    metrics_df = pd.DataFrame(metric_rows)
    # Add a readable label for presentation; retain machine-readable feature IDs.
    metrics_df["feature_label"] = metrics_df["dropped_feature"].map(
        lambda name: "Все признаки" if name == "none" else FEATURE_LABELS.get(name, name)
    )
    metrics_df.to_csv(output_dir / "metrics_by_feature.csv", index=False)

    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    predictions_df.to_csv(output_dir / "predictions_by_feature.csv", index=False)

    by_mh_df = pd.DataFrame(by_mh_rows)
    by_mh_df.to_csv(output_dir / "metrics_by_feature_and_mH.csv", index=False)

    if args.save_baseline_model:
        joblib.dump(baseline_model, output_dir / "baseline_linear_regression_model.joblib")

    # Save the exact run configuration for reproducibility.
    config = {
        "input_csv": str(args.input_csv),
        "test_mH_values": test_mh,
        "n_total_windows": int(len(df)),
        "n_train_windows": int(len(train_df)),
        "n_test_windows": int(len(test_df)),
        "target": TARGET_COLUMN,
        "logical_input_features": LOGICAL_FEATURES,
        "numeric_features": NUMERIC_COLUMNS,
        "categorical_features": CATEGORICAL_COLUMNS,
        "categorical_feature_removal_rule": "sensor_id is removed as one complete OneHotEncoder feature group",
        "preprocessing": "StandardScaler for numeric columns; OneHotEncoder(handle_unknown='ignore') for sensor_id",
        "estimator": "sklearn.linear_model.LinearRegression",
    }
    with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

    # Plot 1: change in MAE relative to baseline. Positive means that removing
    # the feature made the MAE worse, so the omitted feature was useful here.
    ablation = metrics_df.loc[metrics_df["dropped_feature"] != "none"].copy()
    ablation = ablation.sort_values("delta_MAE", ascending=True)
    labels = [FEATURE_LABELS.get(name, name) for name in ablation["dropped_feature"]]
    fig_height = max(7.0, 0.42 * len(ablation))
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(labels, ablation["delta_MAE"])
    ax.axvline(0.0, linestyle="--", linewidth=1.2, label="Без изменения относительно baseline")
    ax.set_xlabel("Изменение MAE после исключения признака")
    ax.set_ylabel("Исключённый признак")
    ax.set_title("Leave-One-Feature-Out: влияние признаков на MAE")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "delta_mae_by_feature.png", dpi=200)
    plt.close(fig)

    # Plot 2: absolute MAE for baseline and all ablation runs.
    plot_df = metrics_df.copy()
    plot_df = plot_df.sort_values("MAE", ascending=True)
    labels = [FEATURE_LABELS.get(name, "Все признаки" if name == "none" else name)
              for name in plot_df["dropped_feature"]]
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(labels, plot_df["MAE"])
    ax.axvline(baseline_metrics["MAE"], linestyle="--", linewidth=1.2,
               label="Baseline: все признаки")
    ax.set_xlabel("MAE")
    ax.set_ylabel("Вариант модели")
    ax.set_title("Leave-One-Feature-Out: MAE для каждого варианта модели")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mae_by_feature.png", dpi=200)
    plt.close(fig)

    # Plot 3: corresponding change in R2; positive is an improvement.
    ablation_r2 = metrics_df.loc[metrics_df["dropped_feature"] != "none"].copy()
    ablation_r2 = ablation_r2.sort_values("delta_R2", ascending=True)
    labels = [FEATURE_LABELS.get(name, name) for name in ablation_r2["dropped_feature"]]
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(labels, ablation_r2["delta_R2"])
    ax.axvline(0.0, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Изменение R² после исключения признака")
    ax.set_ylabel("Исключённый признак")
    ax.set_title("Leave-One-Feature-Out: изменение R²")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "delta_r2_by_feature.png", dpi=200)
    plt.close(fig)

    print("\n" + "=" * 78)
    print("ИТОГОВАЯ ТАБЛИЦА")
    print("=" * 78)
    display_columns = ["dropped_feature", "MAE", "RMSE", "R2", "delta_MAE", "delta_RMSE", "delta_R2"]
    print(metrics_df[display_columns].round(6).to_string(index=False))
    print(f"\nРезультаты сохранены: {output_dir.resolve()}")
    print("Созданы: metrics_by_feature.csv, predictions_by_feature.csv,")
    print("         metrics_by_feature_and_mH.csv, delta_mae_by_feature.png,")
    print("         mae_by_feature.png, delta_r2_by_feature.png,")
    print("         experiment_config.json")


if __name__ == "__main__":
    main()
