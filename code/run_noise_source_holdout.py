#!/usr/bin/env python3
"""Evaluate XGBoost and linear regression on clean/noisy held-out time series.

The split is performed by source_file, stratified by m_H. All windows from one
Post*.txt source remain together. Models are trained only on clean training
rows. Gaussian noise is applied only to held-out test concentrations.

For overlapping windows from the same source file, the same source timestamp
receives the same noise realization, preserving consistency between windows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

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


LR_FEATURE_COLUMNS = [
    "concentration_max", "concentration_min", "concentration_mean",
    "concentration_std", "concentration_median", "concentration_q25",
    "concentration_q75", "d1_max", "d1_min", "d1_mean", "d1_std",
    "d2_max", "d2_min", "d2_mean", "d2_std",
]
LR_NUMERIC_COLUMNS = LR_FEATURE_COLUMNS + ["diameter_um"]
LR_CATEGORICAL_COLUMNS = ["sensor_id"]
META_COLUMNS = ["source_file", "window_id", "m_H", "diameter_um", "sensor_id"]
DEFAULT_NOISE_LEVELS = [0.00, 0.01, 0.05, 0.10]


def ordered_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    columns = [name for name in frame.columns if name.startswith(prefix)]
    return sorted(columns, key=lambda name: int(name.rsplit("_", 1)[1]))


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label}: отсутствуют столбцы: {missing}")


def extract_features(time: np.ndarray, concentration: np.ndarray) -> dict[str, float]:
    """Use exactly the feature formulas from code/build_all_data.py."""
    first_derivative = np.gradient(concentration, time)
    second_derivative = np.gradient(first_derivative, time)
    return {
        "concentration_max": float(np.max(concentration)),
        "concentration_min": float(np.min(concentration)),
        "concentration_mean": float(np.mean(concentration)),
        "concentration_std": float(np.std(concentration)),
        "concentration_median": float(np.median(concentration)),
        "concentration_q25": float(np.percentile(concentration, 25)),
        "concentration_q75": float(np.percentile(concentration, 75)),
        "d1_max": float(np.max(first_derivative)),
        "d1_min": float(np.min(first_derivative)),
        "d1_mean": float(np.mean(first_derivative)),
        "d1_std": float(np.std(first_derivative)),
        "d2_max": float(np.max(second_derivative)),
        "d2_min": float(np.min(second_derivative)),
        "d2_mean": float(np.mean(second_derivative)),
        "d2_std": float(np.std(second_derivative)),
    }


def load_and_align(
    raw_path: Path, feature_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    raw = pd.read_csv(raw_path).reset_index(drop=True)
    features = pd.read_csv(feature_path)

    require_columns(raw, META_COLUMNS, str(raw_path))
    require_columns(features, META_COLUMNS + LR_FEATURE_COLUMNS, str(feature_path))

    time_columns = ordered_columns(raw, "time_")
    concentration_columns = ordered_columns(raw, "concentration_")
    if len(time_columns) != 50 or len(concentration_columns) != 50:
        raise ValueError(
            f"Ожидалось по 50 временных и концентрационных столбцов; "
            f"получено {len(time_columns)} и {len(concentration_columns)}."
        )
    expected_suffixes = [f"{index:03d}" for index in range(50)]
    if [c.rsplit("_", 1)[1] for c in time_columns] != expected_suffixes:
        raise ValueError("Индексы time_XXX должны идти от 000 до 049 без пропусков.")
    if [c.rsplit("_", 1)[1] for c in concentration_columns] != expected_suffixes:
        raise ValueError("Индексы concentration_XXX должны идти от 000 до 049 без пропусков.")

    if raw["window_id"].duplicated().any() or features["window_id"].duplicated().any():
        raise ValueError("window_id должен быть уникальным в обоих CSV.")
    if len(raw) != len(features):
        raise ValueError(f"Число строк не совпадает: raw={len(raw)}, features={len(features)}")

    # Align feature rows to the exact raw_windows order using window_id.
    feature_indexed = features.set_index("window_id", drop=False)
    missing = sorted(set(raw["window_id"]) - set(feature_indexed.index))
    extra = sorted(set(feature_indexed.index) - set(raw["window_id"]))
    if missing or extra:
        raise ValueError(
            f"Наборы window_id различаются: отсутствуют в features={len(missing)}, "
            f"лишние в features={len(extra)}."
        )
    aligned = feature_indexed.loc[raw["window_id"].tolist()].reset_index(drop=True)

    for column in ["source_file"]:
        if not raw[column].astype(str).equals(aligned[column].astype(str)):
            raise ValueError(f"Несовпадение {column} между raw_windows и feature_windows.")
    for column in ["m_H", "diameter_um", "sensor_id"]:
        a = pd.to_numeric(raw[column], errors="raise").to_numpy(dtype=float)
        b = pd.to_numeric(aligned[column], errors="raise").to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=0.0, atol=1e-12):
            raise ValueError(f"Несовпадение {column} между raw_windows и feature_windows.")

    if raw["source_file"].isna().any() or raw["m_H"].isna().any():
        raise ValueError("source_file и m_H не должны содержать пустых значений.")
    if not np.isfinite(raw[time_columns + concentration_columns].to_numpy(dtype=float)).all():
        raise ValueError("В raw_windows обнаружены NaN или бесконечные значения.")
    if not np.isfinite(aligned[LR_FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("В статистических признаках обнаружены NaN или бесконечные значения.")

    return raw, aligned, time_columns, concentration_columns


def make_group_split(
    raw: pd.DataFrame, test_size: float, random_state: int
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Select held-out source files independently within every m_H level."""
    grouped = raw.groupby("source_file", sort=True).agg(
        n_windows=("window_id", "size"),
        n_mH=("m_H", "nunique"),
        m_H=("m_H", "first"),
    )
    if (grouped["n_mH"] != 1).any():
        raise ValueError("Один source_file связан более чем с одним значением m_H.")
    if (grouped["n_windows"] != 23).any():
        bad = grouped.loc[grouped["n_windows"] != 23, "n_windows"].value_counts().to_dict()
        raise ValueError(f"Ожидалось 23 окна на source_file; обнаружены другие размеры: {bad}")

    rng = np.random.default_rng(random_state)
    split_rows: list[dict] = []
    test_sources: set[str] = set()
    for m_h, level_group in grouped.groupby("m_H", sort=True):
        sources = np.array(sorted(level_group.index.astype(str).tolist()), dtype=object)
        if len(sources) < 2:
            raise ValueError(f"Для m_H={m_h:g} недостаточно исходных файлов для разделения.")
        n_test = max(1, int(math.ceil(len(sources) * test_size)))
        if n_test >= len(sources):
            raise ValueError(f"Доля теста слишком велика для m_H={m_h:g}.")
        chosen = set(rng.permutation(sources)[:n_test].tolist())
        test_sources.update(chosen)
        for source in sources:
            split_rows.append({
                "source_file": str(source),
                "m_H": float(m_h),
                "split": "test" if str(source) in chosen else "train",
                "n_windows": int(grouped.loc[source, "n_windows"]),
            })

    is_test = raw["source_file"].astype(str).isin(test_sources).to_numpy()
    train_idx = np.flatnonzero(~is_test)
    test_idx = np.flatnonzero(is_test)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("После группового разделения обучающая или тестовая часть пуста.")
    if set(raw.iloc[train_idx]["source_file"]) & set(raw.iloc[test_idx]["source_file"]):
        raise RuntimeError("Обнаружена утечка source_file между train и test.")
    return train_idx, test_idx, pd.DataFrame(split_rows).sort_values(["m_H", "source_file"])


def normalize_sensor(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise")
    if not np.allclose(numeric.to_numpy(dtype=float), np.round(numeric.to_numpy(dtype=float))):
        raise ValueError("sensor_id должен содержать целочисленные идентификаторы.")
    return numeric.astype(int).astype(str)


def make_xgb_matrix(
    raw_part: pd.DataFrame,
    concentration_columns: list[str],
    sensor_levels: list[str],
) -> pd.DataFrame:
    result = raw_part[concentration_columns + ["diameter_um"]].copy()
    result["diameter_um"] = pd.to_numeric(result["diameter_um"], errors="raise")
    sensor_values = normalize_sensor(raw_part["sensor_id"])
    for level in sensor_levels:
        result[f"sensor_{level}"] = (sensor_values.to_numpy() == level).astype(float)
    result = result.astype(float)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("В матрице признаков XGBoost обнаружены NaN или бесконечности.")
    return result.reset_index(drop=True)


def make_lr_matrix(feature_part: pd.DataFrame) -> pd.DataFrame:
    result = feature_part[LR_NUMERIC_COLUMNS + LR_CATEGORICAL_COLUMNS].copy()
    for column in LR_NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="raise")
    result["sensor_id"] = normalize_sensor(result["sensor_id"])
    return result.reset_index(drop=True)


def recompute_lr_features(
    raw_part: pd.DataFrame,
    time_columns: list[str],
    concentration_columns: list[str],
) -> pd.DataFrame:
    """Recalculate LR features from each (possibly noisy) raw test window."""
    time_values = raw_part[time_columns].to_numpy(dtype=float)
    concentration_values = raw_part[concentration_columns].to_numpy(dtype=float)
    rows = [
        extract_features(time_values[index], concentration_values[index])
        for index in range(len(raw_part))
    ]
    result = pd.DataFrame(rows)
    result["diameter_um"] = pd.to_numeric(raw_part["diameter_um"], errors="raise").to_numpy()
    result["sensor_id"] = normalize_sensor(raw_part["sensor_id"]).to_numpy()
    return result[LR_NUMERIC_COLUMNS + LR_CATEGORICAL_COLUMNS]


def add_noise_consistently_by_source(
    test_raw: pd.DataFrame,
    time_columns: list[str],
    concentration_columns: list[str],
    noise_fraction: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Add pointwise relative Gaussian noise, consistently across overlaps.

    For each source_file and each distinct time value, one perturbation is
    sampled: epsilon ~ Normal(0, (p * abs(C))**2). The same perturbation is
    reused in every overlapping window containing that source observation.
    """
    noisy = test_raw.copy().reset_index(drop=True)
    if noise_fraction == 0.0:
        return noisy

    for source_file, index_labels in noisy.groupby("source_file", sort=False).groups.items():
        positions = np.asarray(list(index_labels), dtype=int)
        time_matrix = noisy.loc[positions, time_columns].to_numpy(dtype=float)
        concentration_matrix = noisy.loc[positions, concentration_columns].to_numpy(dtype=float)

        # CSV round-trip can change the last floating digits; round only the
        # key used to identify repeated samples, not the actual time values.
        time_keys = np.round(time_matrix.reshape(-1), decimals=10)
        unique_times, inverse = np.unique(time_keys, return_inverse=True)
        concentration_flat = concentration_matrix.reshape(-1)
        sums = np.bincount(inverse, weights=concentration_flat, minlength=len(unique_times))
        counts = np.bincount(inverse, minlength=len(unique_times))
        concentration_by_time = sums / counts
        deviations = np.abs(concentration_flat - concentration_by_time[inverse])
        tolerance = max(1e-10, 1e-9 * float(np.max(np.abs(concentration_by_time))))
        if float(np.max(deviations)) > tolerance:
            raise ValueError(
                f"Для {source_file} одному моменту времени соответствуют разные концентрации."
            )

        perturbations = rng.normal(
            loc=0.0,
            scale=noise_fraction * np.abs(concentration_by_time),
            size=len(unique_times),
        )
        noisy_matrix = concentration_matrix + perturbations[inverse].reshape(concentration_matrix.shape)
        noisy.loc[positions, concentration_columns] = noisy_matrix

    return noisy


def create_xgb_model(random_state: int, n_jobs: int) -> XGBRegressor:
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


def create_lr_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), LR_NUMERIC_COLUMNS),
            ("sensor", OneHotEncoder(handle_unknown="ignore"), LR_CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ])


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias": float(np.mean(y_pred - y_true)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def noise_seed(random_state: int, dataset_name: str, noise_fraction: float, repeat: int) -> int:
    dataset_offset = 0 if dataset_name == "dataset1" else 100_000
    level_code = int(round(noise_fraction * 100_000))
    return random_state + dataset_offset + level_code * 10 + repeat


def summarize_predictions(
    dataset_name: str,
    model_name: str,
    noise_percent: float,
    repeat: int,
    raw_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[dict, list[dict], pd.DataFrame]:
    global_metrics = calculate_metrics(y_true, y_pred)
    grouped_rows: list[dict] = []
    grouping = pd.DataFrame({"m_H": y_true, "y_pred": y_pred})
    for m_h, group in grouping.groupby("m_H", sort=True):
        true_level = group["m_H"].to_numpy(dtype=float)
        pred_level = group["y_pred"].to_numpy(dtype=float)
        level_mae = float(mean_absolute_error(true_level, pred_level))
        level_rmse = float(np.sqrt(mean_squared_error(true_level, pred_level)))
        level_bias = float(np.mean(pred_level - true_level))
        source_count = raw_test.loc[raw_test["m_H"].astype(float) == float(m_h), "source_file"].nunique()
        grouped_rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "noise_percent": noise_percent,
            "repeat": repeat,
            "m_H": float(m_h),
            "n_test_windows": int(len(group)),
            "n_test_source_files": int(source_count),
            "MAE": level_mae,
            "RMSE": level_rmse,
            "bias": level_bias,
            "relative_accuracy_percent": float((1.0 - level_mae / float(m_h)) * 100.0),
        })

    run_row = {
        "dataset": dataset_name,
        "model": model_name,
        "noise_percent": noise_percent,
        "repeat": repeat,
        "n_test_windows": int(len(y_true)),
        "n_test_source_files": int(raw_test["source_file"].nunique()),
        "mean_relative_accuracy_percent": float(
            np.mean([row["relative_accuracy_percent"] for row in grouped_rows])
        ),
        **global_metrics,
    }
    prediction_frame = raw_test[["source_file", "window_id", "m_H"]].reset_index(drop=True).copy()
    prediction_frame["dataset"] = dataset_name
    prediction_frame["model"] = model_name
    prediction_frame["noise_percent"] = noise_percent
    prediction_frame["repeat"] = repeat
    prediction_frame["m_H_pred"] = y_pred
    prediction_frame["error"] = y_pred - y_true
    prediction_frame.rename(columns={"m_H": "m_H_true"}, inplace=True)
    return run_row, grouped_rows, prediction_frame


def plot_accuracy_by_mH(summary: pd.DataFrame, output_path: Path, dataset: str, model: str) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    noise_values = sorted(summary["noise_percent"].unique())
    for noise_percent in noise_values:
        part = summary[summary["noise_percent"] == noise_percent].sort_values("m_H")
        x = part["m_H"].to_numpy(dtype=float)
        y = part["accuracy_mean"].to_numpy(dtype=float)
        std = part["accuracy_std"].to_numpy(dtype=float)
        label = f"Шум {noise_percent:g}%"
        line, = ax.plot(x, y, marker="o", linewidth=1.8, markersize=4, label=label)
        ax.fill_between(x, y - std, y + std, color=line.get_color(), alpha=0.12)

    model_label = "XGBoost" if model == "xgboost" else "Линейная регрессия"
    dataset_label = "Набор данных 1" if dataset == "dataset1" else "Набор данных 2"
    ax.set_xlabel(r"Коэффициент Хеллмана $m_H$")
    ax.set_ylabel("Относительная точность восстановления, %")
    ax.set_title(f"Влияние шума на точность восстановления: {dataset_label}, {model_label}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize_global_runs(runs: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        "MAE", "RMSE", "bias", "R2", "mean_relative_accuracy_percent"
    ]
    summary = runs.groupby(["dataset", "model", "noise_percent"], as_index=False).agg(
        repetitions=("repeat", "count"),
        **{f"{column}_mean": (column, "mean") for column in value_columns},
        **{f"{column}_std": (column, "std") for column in value_columns},
    )
    std_columns = [f"{column}_std" for column in value_columns]
    summary[std_columns] = summary[std_columns].fillna(0.0)
    return summary.sort_values(["dataset", "model", "noise_percent"])


def summarize_mH_runs(by_mH: pd.DataFrame) -> pd.DataFrame:
    summary = by_mH.groupby(
        ["dataset", "model", "noise_percent", "m_H"], as_index=False
    ).agg(
        repetitions=("repeat", "count"),
        accuracy_mean=("relative_accuracy_percent", "mean"),
        accuracy_std=("relative_accuracy_percent", "std"),
        MAE_mean=("MAE", "mean"),
        RMSE_mean=("RMSE", "mean"),
        bias_mean=("bias", "mean"),
    )
    summary["accuracy_std"] = summary["accuracy_std"].fillna(0.0)
    return summary.sort_values(["dataset", "model", "noise_percent", "m_H"])


def run_dataset(
    dataset_name: str,
    raw_path: Path,
    feature_path: Path,
    output_root: Path,
    noise_levels: list[float],
    repeats: int,
    test_size: float,
    random_state: int,
    n_jobs: int,
) -> tuple[list[dict], list[dict], list[pd.DataFrame], pd.DataFrame]:
    print(f"\n{'=' * 78}\n{dataset_name.upper()}\n{'=' * 78}")
    raw, features, time_columns, concentration_columns = load_and_align(raw_path, feature_path)
    train_idx, test_idx, split_table = make_group_split(raw, test_size, random_state)
    train_raw = raw.iloc[train_idx].reset_index(drop=True)
    test_raw = raw.iloc[test_idx].reset_index(drop=True)
    train_features = features.iloc[train_idx].reset_index(drop=True)
    test_features = features.iloc[test_idx].reset_index(drop=True)
    y_train = pd.to_numeric(train_raw["m_H"], errors="raise").to_numpy(dtype=float)
    y_test = pd.to_numeric(test_raw["m_H"], errors="raise").to_numpy(dtype=float)

    if set(train_raw["source_file"]) & set(test_raw["source_file"]):
        raise RuntimeError("Утечка source_file между обучением и тестом.")
    if set(np.unique(y_test)) != set(np.unique(y_train)):
        raise ValueError("В train и test должны присутствовать все уровни m_H.")

    print(
        f"Исходных рядов: {raw['source_file'].nunique()} | "
        f"train: {train_raw['source_file'].nunique()} рядов / {len(train_raw)} окон | "
        f"test: {test_raw['source_file'].nunique()} рядов / {len(test_raw)} окон"
    )

    sensor_levels = sorted(normalize_sensor(raw["sensor_id"]).unique().tolist())
    xgb_train = make_xgb_matrix(train_raw, concentration_columns, sensor_levels)
    lr_train = make_lr_matrix(train_features)

    # Check the feature reconstruction on clean test rows against the stored table.
    clean_recomputed = recompute_lr_features(test_raw, time_columns, concentration_columns)
    stored_clean = make_lr_matrix(test_features)
    reconstructed_values = clean_recomputed[LR_NUMERIC_COLUMNS].to_numpy(dtype=float)
    stored_values = stored_clean[LR_NUMERIC_COLUMNS].to_numpy(dtype=float)
    if not np.allclose(reconstructed_values, stored_values, rtol=1e-8, atol=1e-10):
        max_difference = float(np.max(np.abs(reconstructed_values - stored_values)))
        raise ValueError(
            "Повторный расчёт признаков по чистым raw_windows не совпал с feature_windows; "
            f"максимальное абсолютное отличие={max_difference:.3e}."
        )

    print("Обучение XGBoost на чистой обучающей выборке...")
    xgb_model = create_xgb_model(random_state, n_jobs)
    xgb_model.fit(xgb_train, y_train)

    print("Обучение линейной регрессии на чистых статистических признаках...")
    lr_model = create_lr_model()
    lr_model.fit(lr_train, y_train)

    model_predictions: dict[str, list[pd.DataFrame]] = {"xgboost": [], "linear_regression": []}
    run_rows: list[dict] = []
    by_mH_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    for noise_fraction in noise_levels:
        run_repeats = [1] if noise_fraction == 0.0 else list(range(1, repeats + 1))
        for repeat in run_repeats:
            seed = noise_seed(random_state, dataset_name, noise_fraction, repeat)
            rng = np.random.default_rng(seed)
            noisy_test_raw = add_noise_consistently_by_source(
                test_raw,
                time_columns,
                concentration_columns,
                noise_fraction,
                rng,
            )
            noise_percent = noise_fraction * 100.0

            xgb_test = make_xgb_matrix(noisy_test_raw, concentration_columns, sensor_levels)
            xgb_pred = np.asarray(xgb_model.predict(xgb_test), dtype=float)
            xgb_run, xgb_levels, xgb_predictions = summarize_predictions(
                dataset_name, "xgboost", noise_percent, repeat,
                noisy_test_raw, y_test, xgb_pred,
            )
            xgb_run.update({
                "n_train_windows": int(len(train_raw)),
                "n_train_source_files": int(train_raw["source_file"].nunique()),
                "noise_seed": int(seed),
            })
            run_rows.append(xgb_run)
            by_mH_rows.extend(xgb_levels)
            prediction_frames.append(xgb_predictions)

            lr_test = recompute_lr_features(
                noisy_test_raw, time_columns, concentration_columns
            )
            lr_pred = np.asarray(lr_model.predict(lr_test), dtype=float)
            lr_run, lr_levels, lr_predictions = summarize_predictions(
                dataset_name, "linear_regression", noise_percent, repeat,
                noisy_test_raw, y_test, lr_pred,
            )
            lr_run.update({
                "n_train_windows": int(len(train_raw)),
                "n_train_source_files": int(train_raw["source_file"].nunique()),
                "noise_seed": int(seed),
            })
            run_rows.append(lr_run)
            by_mH_rows.extend(lr_levels)
            prediction_frames.extend([lr_predictions])

            print(
                f"Шум {noise_percent:>4.0f}% | повтор {repeat}/{1 if noise_fraction == 0.0 else repeats} | "
                f"XGB MAE={xgb_run['MAE']:.6f}, R2={xgb_run['R2']:.6f} | "
                f"LR MAE={lr_run['MAE']:.6f}, R2={lr_run['R2']:.6f}"
            )

    split_path = output_root / dataset_name / "source_file_split.csv"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_table.to_csv(split_path, index=False)
    return run_rows, by_mH_rows, prediction_frames, split_table


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Проверка устойчивости XGBoost и линейной регрессии к шуму в тестовых временных рядах."
    )
    parser.add_argument("--dataset1-raw", type=Path, default=Path("output/dataset1/raw_windows.csv"))
    parser.add_argument("--dataset1-features", type=Path, default=Path("output/dataset1/feature_windows.csv"))
    parser.add_argument("--dataset2-raw", type=Path, default=Path("output/dataset2/raw_windows.csv"))
    parser.add_argument("--dataset2-features", type=Path, default=Path("output/dataset2/feature_windows.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/results/noise_source_holdout"))
    parser.add_argument("--test-size", type=float, default=0.20,
                        help="Доля source_file для теста внутри каждого уровня m_H (по умолчанию 0.20).")
    parser.add_argument("--repeats", type=int, default=5,
                        help="Число шумовых реализаций для каждого ненулевого уровня шума.")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=DEFAULT_NOISE_LEVELS,
                        help="Относительные уровни шума как доли: 0 0.01 0.05 0.10.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    if not 0.0 < args.test_size < 1.0:
        raise ValueError("--test-size должен находиться строго между 0 и 1.")
    if args.repeats < 1:
        raise ValueError("--repeats должен быть не меньше 1.")
    noise_levels = sorted(set(float(value) for value in args.noise_levels) | {0.0})
    if any(value < 0.0 or value > 1.0 for value in noise_levels):
        raise ValueError("Уровни шума должны быть долями от 0 до 1.")

    input_paths = [
        args.dataset1_raw, args.dataset1_features,
        args.dataset2_raw, args.dataset2_features,
    ]
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Не найден входной файл: {path}")

    output_root = args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    all_run_rows: list[dict] = []
    all_level_rows: list[dict] = []
    all_prediction_frames: list[pd.DataFrame] = []
    split_tables: list[pd.DataFrame] = []

    datasets = [
        ("dataset1", args.dataset1_raw, args.dataset1_features),
        ("dataset2", args.dataset2_raw, args.dataset2_features),
    ]
    for dataset_name, raw_path, feature_path in datasets:
        run_rows, level_rows, prediction_frames, split_table = run_dataset(
            dataset_name=dataset_name,
            raw_path=raw_path,
            feature_path=feature_path,
            output_root=output_root,
            noise_levels=noise_levels,
            repeats=args.repeats,
            test_size=args.test_size,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
        )
        all_run_rows.extend(run_rows)
        all_level_rows.extend(level_rows)
        all_prediction_frames.extend(prediction_frames)
        split_tables.append(
            split_table.assign(dataset=dataset_name)
        )

    runs = pd.DataFrame(all_run_rows)
    by_mH = pd.DataFrame(all_level_rows)
    predictions = pd.concat(all_prediction_frames, ignore_index=True)
    split_all = pd.concat(split_tables, ignore_index=True)
    global_summary = summarize_global_runs(runs)
    mH_summary = summarize_mH_runs(by_mH)

    runs.to_csv(output_root / "metrics_each_run.csv", index=False, float_format="%.10g")
    by_mH.to_csv(output_root / "metrics_by_mH_each_run.csv", index=False, float_format="%.10g")
    predictions.to_csv(output_root / "predictions_all_runs.csv", index=False, float_format="%.10g")
    split_all.to_csv(output_root / "source_file_split_all.csv", index=False)
    global_summary.to_csv(output_root / "metrics_summary_by_noise.csv", index=False, float_format="%.10g")
    mH_summary.to_csv(output_root / "metrics_by_mH_summary.csv", index=False, float_format="%.10g")

    for dataset_name in ["dataset1", "dataset2"]:
        for model_name in ["xgboost", "linear_regression"]:
            part = mH_summary[
                (mH_summary["dataset"] == dataset_name)
                & (mH_summary["model"] == model_name)
            ]
            plot_path = output_root / dataset_name / model_name / "relative_accuracy_by_mH.png"
            plot_accuracy_by_mH(part, plot_path, dataset_name, model_name)

    config = {
        "experiment": "noise robustness on source_file holdout",
        "split": {
            "unit": "source_file",
            "stratified_by": "m_H",
            "test_size_per_m_H": args.test_size,
            "random_state": args.random_state,
            "expected_windows_per_source_file": 23,
        },
        "training": "clean data only; one fit per model and dataset",
        "testing": "held-out clean test series and noisy copies of the same series",
        "noise": {
            "distribution": "independent zero-mean Gaussian perturbation per original source timestamp",
            "formula": "C_noisy = C + epsilon; epsilon ~ Normal(0, (p * abs(C))^2)",
            "levels_fraction": noise_levels,
            "repeats_per_nonzero_level": args.repeats,
            "zero_noise_repeats": 1,
            "overlapping_windows": "same perturbation reused for the same source_file and timestamp",
            "negative_values": "not clipped",
        },
        "linear_regression_features": {
            "derivative": "numpy.gradient(concentration, time)",
            "second_derivative": "numpy.gradient(first_derivative, time)",
            "std": "numpy.std with ddof=0",
            "quantiles": "numpy.percentile at 25 and 75",
        },
        "models": {
            "xgboost": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": args.random_state,
                "n_jobs": args.n_jobs,
            },
            "linear_regression": {
                "numeric_features": LR_NUMERIC_COLUMNS,
                "categorical_features": LR_CATEGORICAL_COLUMNS,
                "preprocessing": "StandardScaler + OneHotEncoder(handle_unknown='ignore')",
                "estimator": "LinearRegression",
            },
        },
        "relative_accuracy": "(1 - MAE_at_mH / m_H) * 100",
    }
    with (output_root / "experiment_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    display_columns = [
        "dataset", "model", "noise_percent", "repetitions",
        "MAE_mean", "RMSE_mean", "R2_mean", "mean_relative_accuracy_percent_mean",
    ]
    print("\nСВОДНЫЕ РЕЗУЛЬТАТЫ")
    print(global_summary[display_columns].round(6).to_string(index=False))
    print(f"\nВсе результаты сохранены в: {output_root.resolve()}")
    print("Построены четыре графика relative_accuracy_by_mH.png — по одному для каждой модели и набора данных.")


if __name__ == "__main__":
    main()
