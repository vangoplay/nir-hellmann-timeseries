#!/usr/bin/env python3
"""Build the four MAE-by-diameter figures from the controlled sensor experiment.

The input is control_all_results.csv produced by run_sensor_diameter_control.py.
For each dataset/model/diameter/sensor-count combination, the script averages
MAE over all sensor subsets of that size and all repeats. It then multiplies
MAE by 100 for display in percentage points, matching the NIR report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = ("dataset1", "dataset2")
MODELS = ("linear_regression", "xgboost")
SENSOR_COUNTS = (1, 2, 3, 4)
LINESTYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Построение графиков MAE в зависимости от диаметра и количества датчиков."
    )
    parser.add_argument(
        "input_csv", type=Path,
        help="control_all_results.csv из run_sensor_diameter_control.py",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("output/figures/sensor_diameter_control"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_summary(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл результатов: {path}")
    frame = pd.read_csv(path)
    required = {"dataset", "model", "diameter_um", "n_sensors", "MAE", "status"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {missing}")

    frame = frame.loc[frame["status"].astype(str).str.lower().eq("ok")].copy()
    if frame.empty:
        raise ValueError("В CSV нет успешно завершённых запусков (status == 'ok').")

    for col in ("diameter_um", "n_sensors", "MAE"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if not np.isfinite(frame[["diameter_um", "n_sensors", "MAE"]].to_numpy()).all():
        raise ValueError("В числовых столбцах найдены NaN или бесконечные значения.")

    frame["n_sensors"] = frame["n_sensors"].astype(int)
    frame["MAE_pp"] = 100.0 * frame["MAE"]
    summary = (
        frame.groupby(["dataset", "model", "diameter_um", "n_sensors"], as_index=False)
        .agg(MAE_pp=("MAE_pp", "mean"), n_runs=("MAE_pp", "size"))
        .sort_values(["dataset", "model", "n_sensors", "diameter_um"])
    )
    return summary


def plot_one(summary: pd.DataFrame, dataset: str, model: str, out: Path, dpi: int) -> None:
    subset = summary.loc[
        (summary["dataset"] == dataset) & (summary["model"] == model)
    ]
    if subset.empty:
        raise ValueError(f"Нет результатов для пары {dataset} / {model}.")

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for i, count in enumerate(SENSOR_COUNTS):
        curve = subset.loc[subset["n_sensors"] == count].sort_values("diameter_um")
        if curve.empty:
            continue
        ax.plot(
            curve["diameter_um"], curve["MAE_pp"],
            linestyle=LINESTYLES[i], marker=MARKERS[i], linewidth=1.8,
            markersize=4.5, label=f"{count} датчик" if count == 1 else f"{count} датчика",
        )

    model_label = "линейная регрессия" if model == "linear_regression" else "XGBoost"
    dataset_label = "Dataset 1" if dataset == "dataset1" else "Dataset 2"
    ax.set_title(f"{dataset_label} — {model_label}")
    ax.set_xlabel("Диаметр частиц, мкм")
    ax.set_ylabel("MAE, % (процентные пункты)")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="best", frameon=True, framealpha=0.92)
    fig.tight_layout()

    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"{dataset}_{'lr' if model == 'linear_regression' else 'xgb'}_by_diameter.png"
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(destination.resolve())


def main() -> None:
    args = parse_args()
    summary = load_summary(args.input_csv)
    for dataset in DATASETS:
        for model in MODELS:
            plot_one(summary, dataset, model, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
