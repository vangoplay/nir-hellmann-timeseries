#!/usr/bin/env python3
"""Контрольный эксперимент: одинаковое число строк при разном числе датчиков.

Запускать из корня проекта ~/nir_ts. Использует функции и препроцессинг
из code/run_sensor_diameter_combinations.py.

Для каждого диаметра, подмножества датчиков и повтора:
- сохраняет исходное разбиение по уровням m_H (holdout TEST_MH);
- для каждого уровня m_H и каждой части train/test определяет минимальное
  число окон, доступное у любого из четырёх датчиков;
- набирает ровно это общее число строк для каждого размера подмножества
  датчиков, распределяя строки максимально равномерно между выбранными
  датчиками;
- использует одинаковую выборку для LR и XGBoost;
- повторяет отбор с несколькими seed и сохраняет результаты в SQLite.

Так число строк на каждом уровне m_H одинаково для конфигураций с 1, 2,
3 и 4 датчиками. Это контролирует размер выборки, но не делает окна разных
датчиков физически независимыми и не превращает их в синхронные каналы.
"""

from __future__ import annotations

import argparse
import itertools
import json
import hashlib
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_sensor_diameter_combinations import (
    TEST_MH,
    NUMERIC_COLUMNS,
    CATEGORICAL_COLUMNS,
    validate_alignment,
    ordered_concentration_columns,
    normalize_sensor,
    fit_evaluate,
)

def parse_args():
    p = argparse.ArgumentParser(
        description="Контрольный перебор с одинаковым числом строк для 1–4 датчиков."
    )
    p.add_argument("--dataset", choices=["dataset1", "dataset2", "both"], default="both")
    p.add_argument("--model", choices=["xgboost", "linear_regression", "both"], default="both")
    p.add_argument("--dataset1-raw", type=Path, default=Path("output/dataset1/raw_windows.csv"))
    p.add_argument("--dataset1-features", type=Path, default=Path("output/dataset1/feature_windows.csv"))
    p.add_argument("--dataset2-raw", type=Path, default=Path("output/dataset2/raw_windows.csv"))
    p.add_argument("--dataset2-features", type=Path, default=Path("output/dataset2/feature_windows.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("output/results/sensor_diameter_equal_n"))
    p.add_argument("--min-sensors", type=int, default=1)
    p.add_argument("--max-sensors", type=int, default=4)
    p.add_argument("--diameters", type=float, nargs="*", default=None,
                   help="Диаметры для контроля, например --diameters 2.5 7.5. По умолчанию все.")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--xgb-estimators", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--n-jobs", type=int, default=-1)
    return p.parse_args()


def init_db(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""
        CREATE TABLE IF NOT EXISTS control_results (
            dataset TEXT NOT NULL,
            diameter_um REAL NOT NULL,
            sensor_ids_json TEXT NOT NULL,
            sensor_names TEXT NOT NULL,
            n_sensors INTEGER NOT NULL,
            repeat_id INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            model TEXT NOT NULL,
            n_train INTEGER NOT NULL,
            n_test INTEGER NOT NULL,
            train_counts_by_mH_json TEXT NOT NULL,
            test_counts_by_mH_json TEXT NOT NULL,
            MAE REAL,
            RMSE REAL,
            R2 REAL,
            bias REAL,
            mean_relative_accuracy_percent REAL,
            mean_relative_error_percent REAL,
            elapsed_seconds REAL,
            status TEXT NOT NULL,
            error TEXT,
            PRIMARY KEY(dataset, diameter_um, sensor_ids_json, repeat_id, model)
        )
    """)
    db.commit()
    return db


def is_done(db, key):
    row = db.execute("""
        SELECT status FROM control_results
        WHERE dataset=? AND diameter_um=? AND sensor_ids_json=? AND repeat_id=? AND model=?
    """, key).fetchone()
    return bool(row and row[0] == "ok")


def save_row(db, row):
    cols = list(row)
    marks = ",".join("?" for _ in cols)
    updates = ",".join(f"{c}=excluded.{c}" for c in cols
                       if c not in ("dataset", "diameter_um", "sensor_ids_json", "repeat_id", "model"))
    db.execute(
        f"INSERT INTO control_results ({','.join(cols)}) VALUES ({marks}) "
        f"ON CONFLICT(dataset,diameter_um,sensor_ids_json,repeat_id,model) "
        f"DO UPDATE SET {updates}",
        [row[c] for c in cols],
    )
    db.commit()


def allocate_counts(total: int, n_sensors: int):
    """Распределить total окон максимально равномерно между n датчиками."""
    q, r = divmod(total, n_sensors)
    return [q + (1 if i < r else 0) for i in range(n_sensors)]


def balanced_indices(raw_part: pd.DataFrame, reference_raw: pd.DataFrame,
                     sensor_set: tuple[str, ...], test_mh: list[float], seed: int):
    """Индексы сбалансированной выборки; N задаётся минимумом по всем 4 датчикам."""
    rng = np.random.default_rng(seed)
    y = raw_part["_mh"].to_numpy(float)
    reference_y = reference_raw["_mh"].to_numpy(float)
    sensors_all = sorted(reference_raw["_sensor"].unique().tolist())
    selected = []

    train_counts = {}
    test_counts = {}

    # Отдельно стратифицируем каждый уровень m_H и train/test.
    levels = sorted(np.unique(y).tolist())
    for level in levels:
        is_level = np.isclose(y, level, atol=1e-10, rtol=0)
        split_name = "test" if any(np.isclose(level, x, atol=1e-10, rtol=0) for x in test_mh) else "train"

        reference_is_level = np.isclose(reference_y, level, atol=1e-10, rtol=0)
        # N — минимум доступных окон на этом уровне среди ВСЕХ четырёх датчиков.
        common_total = min(
            int(np.sum(reference_is_level & (reference_raw["_sensor"].to_numpy() == sensor)))
            for sensor in sensors_all
        )
        available = {}
        for sensor in sensor_set:
            idx = np.flatnonzero(is_level & (raw_part["_sensor"].to_numpy() == sensor))
            available[sensor] = idx

        if common_total < len(sensor_set):
            raise ValueError(
                f"Недостаточно окон для сбалансированного отбора: m_H={level}, "
                f"split={split_name}, common_total={common_total}, "
                f"датчиков в конфигурации={len(sensor_set)}."
            )

        counts = allocate_counts(common_total, len(sensor_set))
        chosen_for_level = []
        for sensor, n_take in zip(sensor_set, counts):
            if n_take == 0:
                continue
            pool = available[sensor]
            chosen = rng.choice(pool, size=n_take, replace=False)
            chosen_for_level.extend(chosen.tolist())

        selected.extend(chosen_for_level)
        target = train_counts if split_name == "train" else test_counts
        target[f"{level:.2f}"] = int(len(chosen_for_level))

    return np.array(sorted(selected), dtype=int), train_counts, test_counts


def export_outputs(db_path: Path, out_dir: Path):
    db = sqlite3.connect(db_path)
    results = pd.read_sql_query("SELECT * FROM control_results ORDER BY dataset,n_sensors,diameter_um,model,repeat_id", db)
    results.to_csv(out_dir / "control_all_results.csv", index=False, encoding="utf-8-sig")

    ok = results[results["status"] == "ok"].copy()
    if not ok.empty:
        group_cols = ["dataset", "n_sensors", "diameter_um", "model"]
        summary = ok.groupby(group_cols).agg(
            n_runs=("MAE", "count"),
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"), R2_std=("R2", "std"),
            bias_mean=("bias", "mean"),
        ).reset_index()
        summary.to_csv(out_dir / "control_summary.csv", index=False, encoding="utf-8-sig")

        by_subset = ok.groupby(
            ["dataset", "diameter_um", "sensor_names", "n_sensors", "model"]
        ).agg(
            n_runs=("MAE", "count"),
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"), R2_mean=("R2", "mean"),
        ).reset_index().sort_values(["dataset", "model", "MAE_mean"])
        by_subset.to_csv(out_dir / "control_subsets_ranked.csv", index=False, encoding="utf-8-sig")
    db.close()


def run_dataset(dataset, raw_path, feat_path, model_names, args, db):
    print(f"\nЗагрузка {dataset}: {raw_path} и {feat_path}", flush=True)
    raw = pd.read_csv(raw_path)
    feat = pd.read_csv(feat_path)
    validate_alignment(raw, feat, dataset)

    concentrations = ordered_concentration_columns(raw)
    if len(concentrations) != 50:
        raise ValueError(f"{dataset}: ожидалось 50 столбцов concentration, найдено {len(concentrations)}.")
    missing = [c for c in ["m_H"] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS if c not in feat.columns]
    if missing:
        raise ValueError(f"{dataset}: отсутствуют признаки: {missing}")

    raw["_mh"] = pd.to_numeric(raw["m_H"], errors="raise").round(2)
    raw["_diameter"] = pd.to_numeric(raw["diameter_um"], errors="raise").round(8)
    raw["_sensor"] = normalize_sensor(raw["sensor_id"])
    feat["_mh"] = pd.to_numeric(feat["m_H"], errors="raise").round(2)
    feat["_diameter"] = pd.to_numeric(feat["diameter_um"], errors="raise").round(8)
    feat["_sensor"] = normalize_sensor(feat["sensor_id"])

    sensors = sorted(raw["_sensor"].unique().tolist(),
                     key=lambda s: (not s.replace(".", "", 1).isdigit(),
                                    float(s) if s.replace(".", "", 1).isdigit() else s))
    diameters_all = sorted(raw["_diameter"].unique().tolist())
    if args.diameters:
        requested = [round(float(x), 8) for x in args.diameters]
        diameters = [d for d in diameters_all if any(np.isclose(d, x, atol=1e-8, rtol=0) for x in requested)]
        missing_d = [x for x in requested if not any(np.isclose(x, d, atol=1e-8, rtol=0) for d in diameters_all)]
        if missing_d:
            raise ValueError(f"{dataset}: не найдены диаметры {missing_d}")
    else:
        diameters = diameters_all

    if len(sensors) != 4:
        raise ValueError(f"{dataset}: ожидалось 4 датчика, найдено {len(sensors)}: {sensors}")
    if args.min_sensors < 1 or args.max_sensors > 4 or args.min_sensors > args.max_sensors:
        raise ValueError("Допустимый диапазон числа датчиков: от 1 до 4.")
    if args.repeats < 1:
        raise ValueError("--repeats должен быть >= 1.")

    sensor_sets = [
        comb for k in range(args.min_sensors, args.max_sensors + 1)
        for comb in itertools.combinations(sensors, k)
    ]
    test_mh = TEST_MH[dataset]
    print(f"{dataset}: датчики={sensors}; диаметры={diameters}", flush=True)
    print(f"Подмножеств датчиков={len(sensor_sets)}; повторов={args.repeats}", flush=True)

    for diameter in diameters:
        raw_d = raw.loc[np.isclose(raw["_diameter"], diameter, atol=1e-8, rtol=0)].reset_index(drop=True).copy()
        feat_d = feat.loc[np.isclose(feat["_diameter"], diameter, atol=1e-8, rtol=0)].reset_index(drop=True).copy()

        for sensor_set in sensor_sets:
            sensor_key = json.dumps(list(sensor_set), ensure_ascii=False, separators=(",", ":"))
            sensor_names = ",".join(
                f"Post{int(float(s))}" if str(s).replace(".", "", 1).isdigit() and float(s).is_integer() else str(s)
                for s in sensor_set
            )
            mask = raw_d["_sensor"].isin(sensor_set).to_numpy()
            raw_part = raw_d.loc[mask].reset_index(drop=True).copy()
            feat_part = feat_d.loc[mask].reset_index(drop=True).copy()

            for repeat_id in range(args.repeats):
                seed = args.random_state + repeat_id
                seed_material = f"{dataset}|{float(diameter):.8f}|{sensor_key}|{seed}".encode("utf-8")
                stable_offset = int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")
                key_seed = (seed + stable_offset) % (2**32 - 1)
                sample_idx, train_counts, test_counts = balanced_indices(
                    raw_part, raw_d, sensor_set, test_mh, key_seed
                )
                sampled_raw = raw_part.iloc[sample_idx].reset_index(drop=True)
                sampled_feat = feat_part.iloc[sample_idx].reset_index(drop=True)

                y = sampled_raw["_mh"].to_numpy(float)
                test_mask = np.isin(y, np.asarray(test_mh, dtype=float))
                train_mask = ~test_mask
                n_train, n_test = int(train_mask.sum()), int(test_mask.sum())

                for model_name in model_names:
                    key = (dataset, float(diameter), sensor_key, repeat_id, model_name)
                    if is_done(db, key):
                        continue
                    started = time.monotonic()
                    try:
                        result = fit_evaluate(
                            model_name, sampled_raw, sampled_feat,
                            train_mask, test_mask, concentrations, sensors, args
                        )
                        row = {
                            "dataset": dataset, "diameter_um": float(diameter),
                            "sensor_ids_json": sensor_key, "sensor_names": sensor_names,
                            "n_sensors": len(sensor_set), "repeat_id": repeat_id, "seed": int(key_seed),
                            "model": model_name, "n_train": n_train, "n_test": n_test,
                            "train_counts_by_mH_json": json.dumps(train_counts, ensure_ascii=False),
                            "test_counts_by_mH_json": json.dumps(test_counts, ensure_ascii=False),
                            "MAE": result["MAE"], "RMSE": result["RMSE"], "R2": result["R2"],
                            "bias": result["bias"],
                            "mean_relative_accuracy_percent": result["mean_relative_accuracy_percent"],
                            "mean_relative_error_percent": result["mean_relative_error_percent"],
                            "elapsed_seconds": time.monotonic() - started,
                            "status": "ok", "error": None,
                        }
                    except Exception as exc:
                        row = {
                            "dataset": dataset, "diameter_um": float(diameter),
                            "sensor_ids_json": sensor_key, "sensor_names": sensor_names,
                            "n_sensors": len(sensor_set), "repeat_id": repeat_id, "seed": int(key_seed),
                            "model": model_name, "n_train": n_train, "n_test": n_test,
                            "train_counts_by_mH_json": json.dumps(train_counts, ensure_ascii=False),
                            "test_counts_by_mH_json": json.dumps(test_counts, ensure_ascii=False),
                            "MAE": None, "RMSE": None, "R2": None, "bias": None,
                            "mean_relative_accuracy_percent": None,
                            "mean_relative_error_percent": None,
                            "elapsed_seconds": time.monotonic() - started,
                            "status": "error", "error": f"{type(exc).__name__}: {exc}"[:1000],
                        }
                    save_row(db, row)

            print(
                f"{dataset}: диаметр={diameter:g}; датчики={sensor_names}; "
                f"train/test на повторе={n_train}/{n_test}",
                flush=True,
            )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.output_dir / "control_results.sqlite"
    db = init_db(db_path)
    model_names = ["xgboost", "linear_regression"] if args.model == "both" else [args.model]
    selected = ["dataset1", "dataset2"] if args.dataset == "both" else [args.dataset]
    paths = {
        "dataset1": (args.dataset1_raw, args.dataset1_features),
        "dataset2": (args.dataset2_raw, args.dataset2_features),
    }
    try:
        for dataset in selected:
            run_dataset(dataset, paths[dataset][0], paths[dataset][1], model_names, args, db)
    finally:
        db.close()
    export_outputs(db_path, args.output_dir)
    print(f"\nГотово. База: {db_path}")
    print(f"CSV: {args.output_dir / 'control_all_results.csv'}")
    print(f"Сводка: {args.output_dir / 'control_summary.csv'}")
    print(f"Рейтинг подмножеств: {args.output_dir / 'control_subsets_ranked.csv'}")
    print("Повторный запуск с теми же параметрами продолжает расчёт и пропускает успешные результаты.")


if __name__ == "__main__":
    main()
