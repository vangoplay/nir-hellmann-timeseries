#!/usr/bin/env python3
"""Create a full 21x21 Pearson correlation matrix for both NIR datasets.

Variables: m_H, diameter_um, 15 statistical features, and four sensor One-Hot
columns. Outputs CSV matrices and annotated square heatmaps for both datasets.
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

FEATURE_COLUMNS = [
    "concentration_max", "concentration_min", "concentration_mean",
    "concentration_std", "concentration_median", "concentration_q25",
    "concentration_q75", "d1_max", "d1_min", "d1_mean", "d1_std",
    "d2_max", "d2_min", "d2_mean", "d2_std",
]
SENSOR_LEVELS = ["0", "1", "2", "3"]
VAR_ORDER = [
    "m_H", "diameter_um", *FEATURE_COLUMNS,
    "sensor_0", "sensor_1", "sensor_2", "sensor_3",
]
DISPLAY_LABELS = [
    r"$m_H$", "Диаметр", r"$C_{max}$", r"$C_{min}$", r"$\bar{C}$",
    r"$\sigma_C$", "Медиана C", r"$Q_{25}(C)$", r"$Q_{75}(C)$",
    r"$d_1^{max}$", r"$d_1^{min}$", r"$\bar{d}_1$", r"$\sigma_{d_1}$",
    r"$d_2^{max}$", r"$d_2^{min}$", r"$\bar{d}_2$", r"$\sigma_{d_2}$",
    "Датчик 0", "Датчик 1", "Датчик 2", "Датчик 3",
]


def prepare_matrix(path: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    needed = ["m_H", "diameter_um", "sensor_id", *FEATURE_COLUMNS]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset}: в {path} отсутствуют столбцы: {missing}")

    numeric = df[["m_H", "diameter_um", *FEATURE_COLUMNS]].apply(pd.to_numeric, errors="raise")
    sensor = df["sensor_id"].astype(str)
    found = set(sensor.unique())
    if found != set(SENSOR_LEVELS):
        raise ValueError(f"{dataset}: ожидались sensor_id 0,1,2,3, найдены {sorted(found)}")
    dummies = pd.get_dummies(sensor, prefix="sensor", dtype=float)
    for level in SENSOR_LEVELS:
        col = f"sensor_{level}"
        if col not in dummies:
            dummies[col] = 0.0
    dummies = dummies[[f"sensor_{level}" for level in SENSOR_LEVELS]]
    matrix_input = pd.concat([numeric.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    matrix_input = matrix_input[VAR_ORDER]

    if not np.isfinite(matrix_input.to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset}: найдены NaN или бесконечные значения.")
    corr = matrix_input.corr(method="pearson")
    if corr.shape != (21, 21):
        raise RuntimeError(f"{dataset}: ожидалась матрица 21x21, получено {corr.shape}")
    if corr.isna().any().any():
        bad = corr.columns[corr.isna().any()].tolist()
        raise ValueError(f"{dataset}: корреляции не определены для столбцов {bad}; проверьте постоянные признаки.")
    return matrix_input, corr


def save_heatmap(corr: pd.DataFrame, dataset: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(15.5, 14.5))
    values = corr.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(np.arange(len(DISPLAY_LABELS)))
    ax.set_yticks(np.arange(len(DISPLAY_LABELS)))
    ax.set_xticklabels(DISPLAY_LABELS, rotation=65, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_yticklabels(DISPLAY_LABELS, fontsize=8)
    ax.set_xticks(np.arange(-0.5, 21, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 21, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(21):
        for j in range(21):
            value = values[i, j]
            color = "white" if abs(value) >= 0.60 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5, color=color)

    title = "Матрица корреляции Пирсона — " + ("Dataset 1" if dataset == "dataset1" else "Dataset 2")
    ax.set_title(title, fontsize=13, pad=18)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
    colorbar.set_label("Коэффициент корреляции Пирсона", rotation=90)
    fig.tight_layout()
    fig.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Полные матрицы корреляции Пирсона 21x21.")
    parser.add_argument("--dataset1-features", type=Path, default=Path("output/dataset1/feature_windows.csv"))
    parser.add_argument("--dataset2-features", type=Path, default=Path("output/dataset2/feature_windows.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/results/pearson_full_matrix"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"matrix_size": "21x21", "method": "Pearson correlation",
                "variables": VAR_ORDER, "display_labels": DISPLAY_LABELS,
                "sensor_id_encoding": "One-Hot with four binary columns"}
    for dataset, path in [("dataset1", args.dataset1_features), ("dataset2", args.dataset2_features)]:
        if not path.is_file():
            raise FileNotFoundError(f"Не найден файл признаков {dataset}: {path}")
        data, corr = prepare_matrix(path, dataset)
        corr.to_csv(args.output_dir / f"pearson_matrix_{dataset}.csv", encoding="utf-8-sig", float_format="%.8f")
        save_heatmap(corr, dataset, args.output_dir / f"pearson_matrix_{dataset}.png")
        manifest[dataset] = {"rows": int(len(data)), "columns": int(data.shape[1]),
                             "min_correlation": float(corr.to_numpy().min()),
                             "max_correlation": float(corr.to_numpy().max())}
        print(f"[{dataset}] matrix={corr.shape}; rows={len(data)}")
        print(f" PNG: {(args.output_dir / f'pearson_matrix_{dataset}.png').resolve()}")
        print(f" CSV: {(args.output_dir / f'pearson_matrix_{dataset}.csv').resolve()}")
    with (args.output_dir / "matrix_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
