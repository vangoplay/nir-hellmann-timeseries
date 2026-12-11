#!/usr/bin/env python3
"""Leave-One-Source-Series-Out (LOSO) experiment for XGBoost and Linear Regression.

Each fold holds out every window belonging to one source_file (23 windows).
Completed folds are stored separately and skipped on restart.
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


def get_concentration_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("concentration_")]
    return sorted(cols, key=lambda c: int(c.rsplit("_", 1)[-1]))


def validate_alignment(raw: pd.DataFrame, features: pd.DataFrame, name: str) -> None:
    if len(raw) != len(features):
        raise ValueError(f"{name}: raw/features row counts differ")
    for col in ("m_H", "source_file", "window_id"):
        if col not in raw or col not in features:
            raise ValueError(f"{name}: missing alignment column {col}")
        a = raw[col].astype(str).to_numpy()
        b = features[col].astype(str).to_numpy()
        if not np.array_equal(a, b):
            raise ValueError(f"{name}: raw/features do not align in column {col}")
    counts = raw.groupby("source_file").size()
    if not (counts == 23).all():
        raise ValueError(f"{name}: expected 23 windows per source_file")


def make_xgb_matrix(raw: pd.DataFrame) -> pd.DataFrame:
    conc_cols = get_concentration_columns(raw)
    if len(conc_cols) != 50:
        raise ValueError(f"Expected 50 concentration columns, found {len(conc_cols)}")
    x = raw[conc_cols + ["diameter_um"]].copy()
    dummies = pd.get_dummies(raw["sensor_id"].astype(str), prefix="sensor", dtype=float)
    # Reindex ensures a stable feature layout in every fold.
    expected_sensor_cols = [f"sensor_{v}" for v in sorted(raw["sensor_id"].astype(str).unique())]
    dummies = dummies.reindex(columns=expected_sensor_cols, fill_value=0.0)
    x = pd.concat([x.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    x = x.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values in XGBoost features")
    return x


def make_lr_pipeline() -> Pipeline:
    prep = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            ("sensor", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline([("preprocessor", prep), ("regression", LinearRegression())])


def metric_row(source_file: str, y_true: np.ndarray, y_pred: np.ndarray,
               n_train: int) -> dict:
    err = y_pred - y_true
    return {
        "source_file": source_file,
        "m_H": float(y_true[0]),
        "n_train": int(n_train),
        "n_test": int(len(y_true)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias": float(np.mean(err)),
        "mean_prediction": float(np.mean(y_pred)),
        "prediction_std": float(np.std(y_pred, ddof=1)) if len(y_pred) > 1 else 0.0,
    }


def run_one(raw: pd.DataFrame, features: pd.DataFrame, dataset: str,
            model_name: str, out_dir: Path, limit_folds: int | None,
            n_jobs: int, random_state: int) -> None:
    validate_alignment(raw, features, dataset)
    groups = sorted(raw["source_file"].astype(str).unique())
    if limit_folds is not None:
        groups = groups[:limit_folds]

    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(exist_ok=True)

    xgb_x = make_xgb_matrix(raw) if model_name == "xgboost" else None
    y_all = raw["m_H"].astype(float).to_numpy()
    source_all = raw["source_file"].astype(str).to_numpy()

    print(f"\n[{dataset} | {model_name}] Всего групп для запуска: {len(groups)}", flush=True)

    for i, source in enumerate(groups, start=1):
        fold_path = folds_dir / f"fold_{i:05d}.csv"
        if fold_path.exists():
            print(f"[{i}/{len(groups)}] Пропуск уже рассчитанного: {source}", flush=True)
            continue

        test_mask = source_all == source
        train_mask = ~test_mask
        if test_mask.sum() != 23:
            raise ValueError(f"{source}: expected 23 test windows, got {test_mask.sum()}")

        y_train = y_all[train_mask]
        y_test = y_all[test_mask]

        if model_name == "xgboost":
            model = XGBRegressor(
                objective="reg:squarederror",
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=n_jobs,
            )
            model.fit(xgb_x.loc[train_mask], y_train)
            pred = model.predict(xgb_x.loc[test_mask])
        else:
            train_df = features.loc[train_mask]
            test_df = features.loc[test_mask]
            x_train = train_df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
            x_test = test_df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
            x_train["sensor_id"] = x_train["sensor_id"].astype(str)
            x_test["sensor_id"] = x_test["sensor_id"].astype(str)
            model = make_lr_pipeline()
            model.fit(x_train, y_train)
            pred = model.predict(x_test)

        result = pd.DataFrame({
            "source_file": source,
            "m_H_true": y_test,
            "m_H_pred": pred,
            "error": pred - y_test,
            "absolute_error": np.abs(pred - y_test),
        })
        # A temporary file prevents a partially written fold from being treated as complete.
        tmp_path = fold_path.with_suffix(".tmp")
        result.to_csv(tmp_path, index=False)
        tmp_path.replace(fold_path)

        metrics = metric_row(source, y_test, pred, int(train_mask.sum()))
        print(
            f"[{i}/{len(groups)}] {source}: MAE={metrics['MAE']:.6f}; "
            f"RMSE={metrics['RMSE']:.6f}",
            flush=True,
        )

    # Rebuild aggregate files from all completed folds, including earlier runs.
    fold_files = sorted(folds_dir.glob("fold_*.csv"))
    if not fold_files:
        print("Нет завершённых fold-файлов.", flush=True)
        return
    predictions = pd.concat((pd.read_csv(p) for p in fold_files), ignore_index=True)
    predictions.to_csv(out_dir / "predictions_oof.csv", index=False)

    rows = []
    for source, part in predictions.groupby("source_file", sort=False):
        y_true = part["m_H_true"].to_numpy(dtype=float)
        y_pred = part["m_H_pred"].to_numpy(dtype=float)
        rows.append(metric_row(str(source), y_true, y_pred, len(raw) - len(part)))
    metrics_by_source = pd.DataFrame(rows).sort_values(["m_H", "source_file"])
    metrics_by_source.to_csv(out_dir / "metrics_by_source_file.csv", index=False)

    by_mh = metrics_by_source.groupby("m_H").agg(
        source_files=("source_file", "count"),
        windows=("n_test", "sum"),
        MAE=("MAE", "mean"),
        RMSE=("RMSE", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        mean_bias=("bias", "mean"),
    ).reset_index()
    by_mh["accuracy_percent"] = (1.0 - by_mh["MAE"] / by_mh["m_H"]) * 100.0
    by_mh.to_csv(out_dir / "metrics_by_mH.csv", index=False)

    yt = predictions["m_H_true"].to_numpy(dtype=float)
    yp = predictions["m_H_pred"].to_numpy(dtype=float)
    overall = {
        "dataset": dataset,
        "model": model_name,
        "completed_source_files": int(metrics_by_source.shape[0]),
        "completed_windows": int(len(predictions)),
        "MAE_OOF": float(mean_absolute_error(yt, yp)),
        "RMSE_OOF": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2_OOF": float(r2_score(yt, yp)) if np.unique(yt).size > 1 else float("nan"),
        "mean_accuracy_by_mH_percent": float(by_mh["accuracy_percent"].mean()),
        "min_accuracy_by_mH_percent": float(by_mh["accuracy_percent"].min()),
    }
    (out_dir / "overall_metrics.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(by_mh["m_H"], by_mh["accuracy_percent"], marker="o", linewidth=2)
    ax.axhline(overall["mean_accuracy_by_mH_percent"], linestyle="--",
               label=f"Средняя: {overall['mean_accuracy_by_mH_percent']:.2f}%")
    ax.axhline(overall["min_accuracy_by_mH_percent"], linestyle=":",
               label=f"Минимальная: {overall['min_accuracy_by_mH_percent']:.2f}%")
    ax.set_xlabel(r"Значение коэффициента Хеллмана $m_H$")
    ax.set_ylabel("Относительная точность восстановления, %")
    ax.set_title(f"Исключение исходных временных рядов — {dataset}, {model_name}")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_by_mH.png", dpi=220)
    plt.close(fig)

    print("\nСводка:", json.dumps(overall, ensure_ascii=False, indent=2), flush=True)
    print(f"Результаты: {out_dir.resolve()}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Leave-One-Source-Series-Out experiment")
    p.add_argument("--dataset", choices=["dataset1", "dataset2", "both"], default="both")
    p.add_argument("--model", choices=["xgboost", "linear_regression", "both"], default="both")
    p.add_argument("--limit-folds", type=int, default=None,
                   help="Ограничить число групп для пробного запуска")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--output-dir", type=Path,
                   default=Path("output/results/leave_one_source_out"))
    args = p.parse_args()

    datasets = ["dataset1", "dataset2"] if args.dataset == "both" else [args.dataset]
    models = ["xgboost", "linear_regression"] if args.model == "both" else [args.model]

    for dataset in datasets:
        raw = pd.read_csv(f"output/{dataset}/raw_windows.csv")
        features = pd.read_csv(f"output/{dataset}/feature_windows.csv")
        for model in models:
            run_one(
                raw, features, dataset, model,
                args.output_dir / dataset / model,
                args.limit_folds, args.n_jobs, args.random_state,
            )


if __name__ == "__main__":
    main()
