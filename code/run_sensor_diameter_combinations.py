#!/usr/bin/env python3
"""Exhaustive sensor/diameter subset experiment for Hellmann coefficient recovery.

For every non-empty subset of sensors and every non-empty subset of diameters,
filter both synchronized representations (raw_windows.csv and feature_windows.csv),
train XGBoost and/or Linear Regression, and evaluate on the fixed baseline m_H holdout.
Results are checkpointed in SQLite and can be resumed safely.

Run from the project root (e.g. ~/nir_ts):
    python code/run_sensor_diameter_combinations.py --dataset both --model both
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

FEATURE_COLUMNS = [
    "concentration_max", "concentration_min", "concentration_mean",
    "concentration_std", "concentration_median", "concentration_q25",
    "concentration_q75", "d1_max", "d1_min", "d1_mean", "d1_std",
    "d2_max", "d2_min", "d2_mean", "d2_std",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS + ["diameter_um"]
CATEGORICAL_COLUMNS = ["sensor_id"]
TEST_MH = {
    "dataset1": [0.08, 0.14],
    "dataset2": [0.18, 0.25, 0.33, 0.35, 0.37],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Перебор сочетаний подмножеств датчиков и диаметров для восстановления m_H."
    )
    p.add_argument("--dataset", choices=["dataset1", "dataset2", "both"], default="both")
    p.add_argument("--model", choices=["xgboost", "linear_regression", "both"], default="both")
    p.add_argument("--dataset1-raw", type=Path, default=Path("output/dataset1/raw_windows.csv"))
    p.add_argument("--dataset1-features", type=Path, default=Path("output/dataset1/feature_windows.csv"))
    p.add_argument("--dataset2-raw", type=Path, default=Path("output/dataset2/raw_windows.csv"))
    p.add_argument("--dataset2-features", type=Path, default=Path("output/dataset2/feature_windows.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("output/results/sensor_diameter_combinations"))
    p.add_argument("--min-sensors", type=int, default=1)
    p.add_argument("--max-sensors", type=int, default=4)
    p.add_argument("--min-diameters", type=int, default=1)
    p.add_argument("--max-diameters", type=int, default=14)
    p.add_argument("--limit-combinations", type=int, default=0,
                   help="Ограничить число сочетаний на каждый датасет; 0 означает без ограничения.")
    p.add_argument("--time-limit-hours", type=float, default=0.0,
                   help="Остановить расчёт по истечении времени; 0 означает без ограничения.")
    p.add_argument("--xgb-estimators", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--plan-only", action="store_true", help="Показать число сочетаний и завершить работу.")
    p.add_argument("--export-only", action="store_true", help="Только экспортировать CSV из существующей SQLite-базы.")
    return p.parse_args()


def ordered_concentration_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("concentration_")]
    try:
        return sorted(cols, key=lambda x: int(x.rsplit("_", 1)[1]))
    except ValueError as exc:
        raise ValueError("Столбцы концентрации должны называться concentration_000, concentration_001, ...") from exc


def normalize_sensor(s: pd.Series) -> pd.Series:
    # Match the string conversion used in the original One-Hot pipeline.
    return s.astype(str).str.strip()


def validate_alignment(raw: pd.DataFrame, feat: pd.DataFrame, dataset: str) -> None:
    if len(raw) != len(feat):
        raise ValueError(f"{dataset}: raw ({len(raw)}) и feature ({len(feat)}) содержат разное число строк.")
    required = ["m_H", "diameter_um", "sensor_id"]
    for c in required:
        if c not in raw or c not in feat:
            raise ValueError(f"{dataset}: отсутствует обязательный столбец {c!r} в одной из таблиц.")
    for c in ("m_H", "diameter_um"):
        a = pd.to_numeric(raw[c], errors="raise").to_numpy(float)
        b = pd.to_numeric(feat[c], errors="raise").to_numpy(float)
        if not np.allclose(a, b, atol=1e-10, rtol=0):
            raise ValueError(f"{dataset}: порядок/значения {c} в raw и feature не совпадают.")
    if not np.array_equal(normalize_sensor(raw["sensor_id"]).to_numpy(),
                           normalize_sensor(feat["sensor_id"]).to_numpy()):
        raise ValueError(f"{dataset}: порядок sensor_id в raw и feature не совпадает.")
    # If identity metadata is present in both tables, require exact order equality.
    for c in ("source_file", "window_id"):
        if (c in raw.columns) != (c in feat.columns):
            raise ValueError(f"{dataset}: столбец {c} присутствует только в одной таблице.")
        if c in raw.columns and not np.array_equal(raw[c].astype(str).to_numpy(), feat[c].astype(str).to_numpy()):
            raise ValueError(f"{dataset}: порядок строк различается по {c}.")


def sensor_label(sensor: str) -> str:
    try:
        n = float(sensor)
        if n.is_integer():
            return f"Post{int(n)}"
    except ValueError:
        pass
    return sensor


def subsets(values: Sequence, min_size: int, max_size: int) -> list[tuple]:
    return [comb for k in range(min_size, min(max_size, len(values)) + 1)
            for comb in itertools.combinations(values, k)]


def count_combinations(n_sensors: int, n_diameters: int,
                        min_sensors: int, max_sensors: int,
                        min_diameters: int, max_diameters: int) -> int:
    s = sum(math.comb(n_sensors, k) for k in range(min_sensors, min(max_sensors, n_sensors) + 1))
    d = sum(math.comb(n_diameters, k) for k in range(min_diameters, min(max_diameters, n_diameters) + 1))
    return s * d


def build_xgb_matrix(raw_part: pd.DataFrame, concentration_cols: list[str], sensor_categories: list[str]) -> pd.DataFrame:
    x = raw_part[concentration_cols + ["diameter_um"]].copy()
    sensor_cat = pd.Categorical(normalize_sensor(raw_part["sensor_id"]), categories=sensor_categories)
    dummies = pd.get_dummies(sensor_cat, dtype=float)
    dummies.columns = [f"sensor_{c}" for c in sensor_categories]
    x = pd.concat([x.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    x = x.astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("В матрице XGBoost найдены NaN или бесконечные значения.")
    return x


def build_lr_pipeline() -> Pipeline:
    transformer = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ("sensor", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
    ])
    return Pipeline([
        ("preprocessor", transformer),
        ("regression", LinearRegression()),
    ])


def metrics_for_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    by_level = []
    for level in sorted(np.unique(y_true)):
        mask = np.isclose(y_true, level, atol=1e-10, rtol=0)
        level_mae = float(mean_absolute_error(y_true[mask], y_pred[mask]))
        by_level.append({
            "m_H": float(level),
            "n_test": int(mask.sum()),
            "MAE": level_mae,
            "relative_accuracy_percent": float((1.0 - level_mae / float(level)) * 100.0),
        })
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else None,
        "bias": float(np.mean(err)),
        "mean_relative_accuracy_percent": float(np.mean([x["relative_accuracy_percent"] for x in by_level])),
        "mean_relative_error_percent": float(np.mean([100.0 - x["relative_accuracy_percent"] for x in by_level])),
        "metrics_by_mH": by_level,
    }


def fit_evaluate(model_name: str, raw_part: pd.DataFrame, feat_part: pd.DataFrame,
                 train_mask: np.ndarray, test_mask: np.ndarray, concentration_cols: list[str],
                 sensor_categories: list[str], args: argparse.Namespace) -> dict:
    if model_name == "xgboost":
        x = build_xgb_matrix(raw_part, concentration_cols, sensor_categories)
        y = pd.to_numeric(raw_part["m_H"], errors="raise").to_numpy(float)
        model = XGBRegressor(
            objective="reg:squarederror", n_estimators=args.xgb_estimators,
            learning_rate=args.learning_rate, max_depth=args.max_depth,
            subsample=0.8, colsample_bytree=0.8, random_state=args.random_state,
            n_jobs=args.n_jobs,
        )
        model.fit(x.loc[train_mask], y[train_mask])
        pred = model.predict(x.loc[test_mask])
        return metrics_for_predictions(y[test_mask], pred)

    x_train = feat_part.loc[train_mask, NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    x_test = feat_part.loc[test_mask, NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    x_train["sensor_id"] = normalize_sensor(x_train["sensor_id"])
    x_test["sensor_id"] = normalize_sensor(x_test["sensor_id"])
    y = pd.to_numeric(feat_part["m_H"], errors="raise").to_numpy(float)
    model = build_lr_pipeline()
    model.fit(x_train, y[train_mask])
    pred = model.predict(x_test)
    return metrics_for_predictions(y[test_mask], pred)


def init_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("""CREATE TABLE IF NOT EXISTS results (
        dataset TEXT NOT NULL,
        combination_id TEXT NOT NULL,
        sensor_ids_json TEXT NOT NULL,
        sensor_names TEXT NOT NULL,
        diameters_json TEXT NOT NULL,
        diameter_values_um TEXT NOT NULL,
        n_sensors INTEGER NOT NULL,
        n_diameters INTEGER NOT NULL,
        n_train INTEGER NOT NULL,
        n_test INTEGER NOT NULL,
        model TEXT NOT NULL,
        MAE REAL,
        RMSE REAL,
        R2 REAL,
        bias REAL,
        mean_relative_accuracy_percent REAL,
        mean_relative_error_percent REAL,
        metrics_by_mH_json TEXT,
        elapsed_seconds REAL,
        status TEXT NOT NULL,
        error TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY(dataset, combination_id, model)
    )""")
    db.commit()
    return db


def completed(db: sqlite3.Connection, dataset: str, combo_id: str, model: str) -> bool:
    row = db.execute("SELECT status FROM results WHERE dataset=? AND combination_id=? AND model=?",
                     (dataset, combo_id, model)).fetchone()
    return bool(row and row[0] == "ok")


def store_result(db: sqlite3.Connection, row: dict) -> None:
    cols = list(row.keys())
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("dataset", "combination_id", "model"))
    sql = f"INSERT INTO results ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT(dataset,combination_id,model) DO UPDATE SET {updates}"
    db.execute(sql, [row[c] for c in cols])
    db.commit()


def export_database(db_path: Path, output_dir: Path) -> None:
    db = sqlite3.connect(db_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [r[1] for r in db.execute("PRAGMA table_info(results)").fetchall()]
    with (output_dir / "all_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for row in db.execute("SELECT * FROM results ORDER BY dataset, n_sensors, n_diameters, model, combination_id"):
            writer.writerow(row)
    # Ranking for each dataset/model; errors go to a separate CSV via all_results.csv.
    with (output_dir / "best_combinations_top100.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "model", "sensor_names", "diameter_values_um", "n_sensors", "n_diameters",
                         "n_train", "n_test", "MAE", "RMSE", "R2", "mean_relative_accuracy_percent",
                         "mean_relative_error_percent"])
        for dataset, model in db.execute("SELECT DISTINCT dataset, model FROM results WHERE status='ok' ORDER BY dataset, model"):
            rows = db.execute("""SELECT dataset, model, sensor_names, diameter_values_um, n_sensors, n_diameters,
                             n_train, n_test, MAE, RMSE, R2, mean_relative_accuracy_percent, mean_relative_error_percent
                             FROM results WHERE dataset=? AND model=? AND status='ok'
                             ORDER BY MAE ASC LIMIT 100""", (dataset, model))
            writer.writerows(rows)
    db.close()


def run_dataset(dataset: str, raw_path: Path, feat_path: Path, model_names: list[str],
                args: argparse.Namespace, db: sqlite3.Connection, deadline: float | None) -> None:
    if not raw_path.is_file() or not feat_path.is_file():
        raise FileNotFoundError(f"{dataset}: не найдены входные файлы: {raw_path} / {feat_path}")
    print(f"\nЗагрузка {dataset}: {raw_path} и {feat_path}", flush=True)
    raw = pd.read_csv(raw_path)
    feat = pd.read_csv(feat_path)
    validate_alignment(raw, feat, dataset)
    concentrations = ordered_concentration_columns(raw)
    if len(concentrations) != 50:
        raise ValueError(f"{dataset}: ожидалось 50 столбцов концентрации, найдено {len(concentrations)}.")
    missing_feat = [c for c in ["m_H"] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS if c not in feat.columns]
    if missing_feat:
        raise ValueError(f"{dataset}: в feature_windows.csv отсутствуют столбцы {missing_feat}")

    raw["_mh"] = pd.to_numeric(raw["m_H"], errors="raise").round(2)
    feat["_mh"] = pd.to_numeric(feat["m_H"], errors="raise").round(2)
    raw["_diameter"] = pd.to_numeric(raw["diameter_um"], errors="raise").round(8)
    feat["_diameter"] = pd.to_numeric(feat["diameter_um"], errors="raise").round(8)
    raw["_sensor"] = normalize_sensor(raw["sensor_id"])
    feat["_sensor"] = normalize_sensor(feat["sensor_id"])

    sensors = sorted(raw["_sensor"].unique().tolist(), key=lambda s: (not s.replace('.', '', 1).isdigit(), float(s) if s.replace('.', '', 1).isdigit() else s))
    diameters = sorted(raw["_diameter"].unique().tolist())
    test_mh = TEST_MH[dataset]
    available_mh = set(raw["_mh"].unique().tolist())
    absent = [x for x in test_mh if round(x, 2) not in available_mh]
    if absent:
        raise ValueError(f"{dataset}: отсутствуют контрольные тестовые значения m_H: {absent}")
    if args.min_sensors < 1 or args.min_diameters < 1:
        raise ValueError("Минимальный размер подмножества должен быть не меньше 1.")
    if args.min_sensors > args.max_sensors or args.min_diameters > args.max_diameters:
        raise ValueError("Минимальный размер подмножества превышает максимальный.")

    sensor_sets = subsets(sensors, args.min_sensors, args.max_sensors)
    diameter_sets = subsets(diameters, args.min_diameters, args.max_diameters)
    total = len(sensor_sets) * len(diameter_sets)
    if args.limit_combinations:
        total_to_run = min(total, args.limit_combinations)
    else:
        total_to_run = total
    print(f"{dataset}: датчики={len(sensors)} {sensors}; диаметры={len(diameters)} {diameters}", flush=True)
    print(f"Тестовые уровни m_H: {test_mh}; всего сочетаний по заданным ограничениям: {total:,}; лимит этого запуска: {total_to_run:,}", flush=True)

    done_in_this_run = 0
    # Diameter subset outer loop: the first two smoke-test combinations are
    # same diameter (2.5 um) with Post0 and Post1, as in the supervisor's example.
    for diam_set in diameter_sets:
        for sensor_set in sensor_sets:
            if args.limit_combinations and done_in_this_run >= args.limit_combinations:
                print(f"{dataset}: достигнут --limit-combinations={args.limit_combinations}.", flush=True)
                return
            if deadline is not None and time.monotonic() >= deadline:
                print("Достигнут лимит времени. Прогресс сохранён; можно продолжить тем же запуском.", flush=True)
                return

            sensor_key = json.dumps(list(sensor_set), ensure_ascii=False, separators=(",", ":"))
            diameter_key = json.dumps([float(x) for x in diam_set], separators=(",", ":"))
            combo_id = f"S{len(sensor_set)}-{sensor_key}|D{len(diam_set)}-{diameter_key}"
            sensor_names = ",".join(sensor_label(s) for s in sensor_set)
            diam_text = ",".join(f"{float(d):g}" for d in diam_set)
            sel_mask = raw["_sensor"].isin(sensor_set).to_numpy() & raw["_diameter"].isin(diam_set).to_numpy()
            raw_part = raw.loc[sel_mask].reset_index(drop=True).copy()
            feat_part = feat.loc[sel_mask].reset_index(drop=True).copy()
            y = raw_part["_mh"].to_numpy(float)
            test_mask = np.isin(y, np.asarray(test_mh, dtype=float))
            train_mask = ~test_mask
            n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
            if n_train == 0 or n_test == 0:
                print(f"Пропуск {combo_id}: пустая train/test часть.", flush=True)
                continue
            if not np.array_equal(raw_part["_mh"].to_numpy(), feat_part["_mh"].to_numpy()):
                raise RuntimeError(f"{dataset}: после фильтрации нарушилось соответствие raw/feature для {combo_id}")

            for model_name in model_names:
                if completed(db, dataset, combo_id, model_name):
                    continue
                started = time.monotonic()
                try:
                    result = fit_evaluate(model_name, raw_part, feat_part, train_mask, test_mask,
                                          concentrations, sensors, args)
                    row = {
                        "dataset": dataset,
                        "combination_id": combo_id,
                        "sensor_ids_json": sensor_key,
                        "sensor_names": sensor_names,
                        "diameters_json": diameter_key,
                        "diameter_values_um": diam_text,
                        "n_sensors": len(sensor_set),
                        "n_diameters": len(diam_set),
                        "n_train": n_train,
                        "n_test": n_test,
                        "model": model_name,
                        "MAE": result["MAE"],
                        "RMSE": result["RMSE"],
                        "R2": result["R2"],
                        "bias": result["bias"],
                        "mean_relative_accuracy_percent": result["mean_relative_accuracy_percent"],
                        "mean_relative_error_percent": result["mean_relative_error_percent"],
                        "metrics_by_mH_json": json.dumps(result["metrics_by_mH"], ensure_ascii=False),
                        "elapsed_seconds": time.monotonic() - started,
                        "status": "ok",
                        "error": None,
                    }
                except Exception as exc:  # keep exhaustive search moving; save diagnostics
                    row = {
                        "dataset": dataset,
                        "combination_id": combo_id,
                        "sensor_ids_json": sensor_key,
                        "sensor_names": sensor_names,
                        "diameters_json": diameter_key,
                        "diameter_values_um": diam_text,
                        "n_sensors": len(sensor_set),
                        "n_diameters": len(diam_set),
                        "n_train": n_train,
                        "n_test": n_test,
                        "model": model_name,
                        "MAE": None, "RMSE": None, "R2": None, "bias": None,
                        "mean_relative_accuracy_percent": None, "mean_relative_error_percent": None,
                        "metrics_by_mH_json": None,
                        "elapsed_seconds": time.monotonic() - started,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}"[:1000],
                    }
                store_result(db, row)
            done_in_this_run += 1
            if done_in_this_run % 10 == 0 or done_in_this_run == 1:
                print(f"{dataset}: обработано сочетаний {done_in_this_run}/{total_to_run}; последние: датчики [{sensor_names}], диаметры [{diam_text}] мкм; train={n_train}, test={n_test}", flush=True)
    print(f"{dataset}: цикл сочетаний завершён.", flush=True)


def main() -> int:
    args = parse_args()
    if args.plan_only:
        n_sensors, n_diameters = 4, 14
        total = count_combinations(n_sensors, n_diameters, args.min_sensors, args.max_sensors,
                                   args.min_diameters, args.max_diameters)
        datasets = 2 if args.dataset == "both" else 1
        models = 2 if args.model == "both" else 1
        print(f"Сочетаний датчики × диаметры на один датасет: {total:,}")
        print(f"Общее число обучений при выбранных наборах/моделях: {total * datasets * models:,}")
        print("Полный перебор по умолчанию включает все непустые подмножества 4 датчиков и 14 диаметров.")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.output_dir / "combinations_results.sqlite"
    if args.export_only:
        if not db_path.exists():
            raise FileNotFoundError(f"База результатов не найдена: {db_path}")
        export_database(db_path, args.output_dir)
        print(f"CSV экспортированы в {args.output_dir}")
        return 0

    model_names = ["xgboost", "linear_regression"] if args.model == "both" else [args.model]
    selected = ["dataset1", "dataset2"] if args.dataset == "both" else [args.dataset]
    deadline = time.monotonic() + args.time_limit_hours * 3600 if args.time_limit_hours > 0 else None
    db = init_db(db_path)
    try:
        for dataset in selected:
            paths = {
                "dataset1": (args.dataset1_raw, args.dataset1_features),
                "dataset2": (args.dataset2_raw, args.dataset2_features),
            }
            run_dataset(dataset, paths[dataset][0], paths[dataset][1], model_names, args, db, deadline)
            if deadline is not None and time.monotonic() >= deadline:
                break
    finally:
        db.close()
    export_database(db_path, args.output_dir)
    print(f"\nГотово. База: {db_path}")
    print(f"Сводные CSV: {args.output_dir / 'all_results.csv'} и {args.output_dir / 'best_combinations_top100.csv'}")
    print("Повторный запуск с теми же параметрами продолжает расчёт и пропускает успешно завершённые сочетания.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nОстановка пользователем. Уже записанные результаты сохранены; повторный запуск продолжит расчёт.", file=sys.stderr)
        raise SystemExit(130)
