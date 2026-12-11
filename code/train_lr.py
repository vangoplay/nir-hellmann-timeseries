#!/usr/bin/env python3
"""Train linear regression on extracted time-series features with explicit m_H holdout."""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURE_COLUMNS = [
    "concentration_max", "concentration_min", "concentration_mean",
    "concentration_std", "concentration_median", "concentration_q25",
    "concentration_q75", "d1_max", "d1_min", "d1_mean", "d1_std",
    "d2_max", "d2_min", "d2_mean", "d2_std",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS + ["diameter_um"]
CATEGORICAL_COLUMNS = ["sensor_id"]


def main():
    parser = argparse.ArgumentParser(
        description="Линейная регрессия для определения коэффициента m_H"
    )
    parser.add_argument("input_csv", type=Path, help="Путь к feature_windows.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--test-mh", type=float, nargs="+", required=True,
        help="Полные значения m_H, откладываемые для тестирования"
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input_csv)

    required = (
        ["m_H", "source_file", "window_id", "D0", "Dz"]
        + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"В таблице отсутствуют столбцы: {missing}")

    test_mh = sorted(set(float(v) for v in args.test_mh))
    available_mh = set(df["m_H"].astype(float).unique())
    missing_mh = set(test_mh) - available_mh
    if missing_mh:
        raise ValueError(f"В таблице отсутствуют заданные тестовые значения m_H: {sorted(missing_mh)}")

    test_mask = df["m_H"].astype(float).isin(test_mh)
    train_df = df.loc[~test_mask].copy()
    test_df = df.loc[test_mask].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Обучающая или тестовая выборка пуста.")

    X_train = train_df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    X_test = test_df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    X_train["sensor_id"] = X_train["sensor_id"].astype(str)
    X_test["sensor_id"] = X_test["sensor_id"].astype(str)
    y_train = train_df["m_H"].astype(float)
    y_test = test_df["m_H"].astype(float)

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            ("sensor", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ])

    print("Обучение линейной регрессии...")
    print(f"Всего окон: {len(df)}")
    print(f"Обучающая выборка: {len(train_df)}")
    print(f"Тестовая выборка: {len(test_df)}")
    print(f"Тестовые значения m_H: {test_mh}")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    errors = predictions - y_test.to_numpy()

    mae = mean_absolute_error(y_test, predictions)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = r2_score(y_test, predictions)

    result = pd.DataFrame({
        "m_H_true": y_test.to_numpy(),
        "m_H_pred": predictions,
        "error": errors,
        "source_file": test_df["source_file"].to_numpy(),
        "window_id": test_df["window_id"].to_numpy(),
    })
    result.to_csv(output_dir / "predictions_test.csv", index=False)

    pd.DataFrame([{
        "MAE": mae, "RMSE": rmse, "R2": r2,
        "n_train": len(train_df), "n_test": len(test_df),
        "test_mH_values": ";".join(f"{v:.2f}" for v in test_mh),
    }]).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame({"m_H": test_mh}).to_csv(
        output_dir / "test_mH_values.csv", index=False
    )

    result["absolute_error"] = result["error"].abs()
    summary = result.groupby("m_H_true").agg(
        windows=("m_H_true", "size"),
        mean_prediction=("m_H_pred", "mean"),
        MAE=("absolute_error", "mean"),
        bias=("error", "mean"),
        prediction_std=("m_H_pred", "std"),
    )
    summary.to_csv(output_dir / "metrics_by_mH.csv")

    print("\nРЕЗУЛЬТАТЫ")
    print(f"MAE : {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R²  : {r2:.6f}")
    print("\nОШИБКА ПО КАЖДОМУ m_H")
    print(summary.round(5).to_string())

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_test, predictions, alpha=0.25, s=12)
    lower = min(y_test.min(), predictions.min())
    upper = max(y_test.max(), predictions.max())
    ax.plot([lower, upper], [lower, upper], linestyle="--",
            label="Идеальное предсказание")
    ax.set_xlabel("Истинное значение m_H")
    ax.set_ylabel("Предсказанное значение m_H")
    ax.set_title("Линейная регрессия: предсказанные и истинные значения")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_true.png", dpi=200)
    plt.close(fig)

    joblib.dump(model, output_dir / "linear_regression_model.joblib")
    print(f"\nРезультаты сохранены в: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
