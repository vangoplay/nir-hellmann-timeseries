#!/usr/bin/env python3
"""Train XGBoost on raw concentration windows with explicit m_H holdout."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Обучение XGBoost на исходных фрагментах временных рядов"
    )
    parser.add_argument("dataset", type=Path, help="Путь к raw_windows.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--test-mh", type=float, nargs="+", required=True,
        help="Полные значения m_H, откладываемые для тестирования"
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    required = {"m_H", "diameter_um", "sensor_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют обязательные столбцы: {sorted(missing)}")

    concentration_cols = sorted(
        [c for c in df.columns if c.startswith("concentration_")],
        key=lambda c: int(c.split("_")[-1])
    )
    if not concentration_cols:
        raise ValueError("Не найдены столбцы concentration_000, concentration_001, ...")

    test_mh = sorted(set(float(v) for v in args.test_mh))
    available_mh = set(df["m_H"].astype(float).unique())
    missing_mh = set(test_mh) - available_mh
    if missing_mh:
        raise ValueError(f"В таблице отсутствуют заданные тестовые значения m_H: {sorted(missing_mh)}")

    test_mask = df["m_H"].astype(float).isin(test_mh).to_numpy()
    if test_mask.all() or (~test_mask).all():
        raise ValueError("Обучающая или тестовая выборка пуста.")

    X = df[concentration_cols + ["diameter_um"]].copy()
    sensor_dummies = pd.get_dummies(df["sensor_id"].astype(str), prefix="sensor", dtype=float)
    X = pd.concat([X.reset_index(drop=True), sensor_dummies.reset_index(drop=True)], axis=1)
    y = df["m_H"].astype(float).to_numpy()

    if not np.isfinite(X.to_numpy(dtype=float)).all() or not np.isfinite(y).all():
        raise ValueError("В данных обнаружены NaN или бесконечные значения")

    X_train, X_test = X.loc[~test_mask], X.loc[test_mask]
    y_train, y_test = y[~test_mask], y[test_mask]

    print(f"Всего окон: {len(df)}")
    print(f"Размер обучающей выборки: {len(X_train)}")
    print(f"Размер тестовой выборки: {len(X_test)}")
    print(f"Значения m_H в тесте: {test_mh}")
    print(f"Количество точек исходного фрагмента: {len(concentration_cols)}")
    print("D0 и Dz не используются как признаки модели.")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(args.output_dir / "xgb_raw_windows.json")

    prediction_data = {
        "m_H_true": y_test,
        "m_H_pred": y_pred,
        "error": y_pred - y_test,
    }
    for col in ("source_file", "window_id"):
        if col in df.columns:
            prediction_data[col] = df.loc[test_mask, col].to_numpy()
    pd.DataFrame(prediction_data).to_csv(
        args.output_dir / "predictions_test.csv", index=False
    )
    pd.DataFrame({"m_H_test": test_mh}).to_csv(
        args.output_dir / "test_mH_values.csv", index=False
    )
    pd.DataFrame([{
        "MAE": mae, "RMSE": rmse, "R2": r2,
        "n_train": len(X_train), "n_test": len(X_test),
        "test_mH_values": ";".join(f"{v:.2f}" for v in test_mh),
    }]).to_csv(args.output_dir / "metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.35, edgecolors="none")
    lower = float(min(y_test.min(), y_pred.min()))
    upper = float(max(y_test.max(), y_pred.max()))
    ax.plot([lower, upper], [lower, upper], "--", linewidth=1.5)
    ax.set_xlabel(r"Истинное значение $m_H$")
    ax.set_ylabel(r"Предсказанное значение $m_H$")
    ax.set_title("Градиентный бустинг: предсказанные и истинные значения")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output_dir / "predicted_vs_true.png", dpi=300)
    plt.close(fig)

    importances = pd.Series(
        model.feature_importances_, index=X.columns
    ).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.sort_values().plot(kind="barh", ax=ax)
    ax.set_xlabel("Важность признака")
    ax.set_title("Наиболее значимые входные признаки XGBoost")
    fig.tight_layout()
    fig.savefig(args.output_dir / "feature_importance.png", dpi=300)
    plt.close(fig)

    print("\nРЕЗУЛЬТАТЫ")
    print(f"MAE : {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R²  : {r2:.6f}")
    print(f"Результаты сохранены в: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
