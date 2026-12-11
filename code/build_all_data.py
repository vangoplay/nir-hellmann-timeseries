#!/usr/bin/env python3
"""Build raw-window and feature-window datasets from Post*.txt files.

Each Post file must contain at least two whitespace-separated columns:
    column 1: time (s)
    column 2: concentration

The script preserves both columns for every sampled window in
raw_windows.csv. It also creates feature_windows.csv for the second ML
approach (feature extraction + linear regression).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

# Backward-compatible defaults: these reproduce the intent of the earlier
# WINDOW_SIZE=50, STEP_SIZE=25 script for data sampled every 0.1 seconds.
DEFAULT_WINDOW_POINTS = 50
DEFAULT_SAMPLE_SPACING_SECONDS = 0.1
DEFAULT_WINDOW_SHIFT_SECONDS = 2.5


def parse_metadata(path: Path, data_root: Path) -> Dict[str, object]:
    """Extract m_H, diameter, sensor number and environment metadata."""
    relative_parts = path.relative_to(data_root).parts

    m_h_values = []
    for part in relative_parts[:-1]:
        match = re.fullmatch(r"(?:template\s+)?(0\.\d{1,2})", part, flags=re.IGNORECASE)
        if match:
            m_h_values.append(float(match.group(1)))

    if len(m_h_values) != 1:
        raise ValueError(
            f"Не удалось однозначно определить m_H из пути: {path}. "
            f"Найдено значений: {m_h_values}"
        )

    try:
        diameter_um = float(path.parent.name)
    except ValueError as exc:
        raise ValueError(f"Не удалось определить диаметр из папки {path.parent}") from exc

    sensor_match = re.fullmatch(r"Post(\d+)\.txt", path.name, flags=re.IGNORECASE)
    if not sensor_match:
        raise ValueError(f"Не удалось определить номер датчика из имени {path.name}")

    metadata: Dict[str, object] = {
        "m_H": m_h_values[0],
        "diameter_um": diameter_um,
        "sensor_id": int(sensor_match.group(1)),
        "source_file": path.relative_to(data_root).as_posix(),
    }

    # env_props.conf layout used in the supplied calculations:
    # GPU id, D0, Dz, U0, z0. These values are retained as metadata for
    # audit/stratified evaluation, but are not automatically fed to ML.
    env_path = path.parent / "env_props.conf"
    if env_path.exists():
        values = []
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                values.append(float(line))
        if len(values) >= 5:
            metadata.update({
                "gpu_id": int(values[0]),
                "D0": values[1],
                "Dz": values[2],
                "U0": values[3],
                "z0": values[4],
            })
        else:
            metadata.update({"gpu_id": np.nan, "D0": np.nan, "Dz": np.nan,
                             "U0": np.nan, "z0": np.nan})
    else:
        metadata.update({"gpu_id": np.nan, "D0": np.nan, "Dz": np.nan,
                         "U0": np.nan, "z0": np.nan})

    return metadata


def read_post_file(path: Path) -> np.ndarray:
    """Read and validate the first two columns: time and concentration."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
    if frame.shape[1] < 2:
        raise ValueError("В файле меньше двух столбцов")

    frame = frame.iloc[:, :2].apply(pd.to_numeric, errors="coerce")
    data = frame.to_numpy(dtype=float)

    if data.shape[0] < 2:
        raise ValueError("В файле меньше двух строк")
    if not np.isfinite(data).all():
        raise ValueError("Обнаружены NaN или бесконечные значения")

    time = data[:, 0]
    if np.any(np.diff(time) <= 0):
        raise ValueError("Временные отметки должны строго возрастать")

    return data


def samples_per_window_step(
    data: np.ndarray,
    sample_spacing_seconds: float,
    window_shift_seconds: float,
    tolerance: float = 1e-4,
) -> Tuple[int, int, float]:
    """Convert requested time intervals to integer source-row strides.

    To avoid silently changing the time grid, requested intervals must be
    integer multiples of the native sampling interval in a Post file.
    """
    time = data[:, 0]
    differences = np.diff(time)
    native_dt = float(np.median(differences))

    if not np.allclose(differences, native_dt, rtol=tolerance, atol=1e-8):
        raise ValueError("Временная сетка файла неравномерная; требуется отдельная ресемплизация")

    def to_stride(requested: float, name: str) -> int:
        if requested <= 0:
            raise ValueError(f"{name} должен быть положительным")
        ratio = requested / native_dt
        stride = int(round(ratio))
        if stride < 1 or not np.isclose(ratio, stride, rtol=tolerance, atol=tolerance):
            raise ValueError(
                f"{name}={requested:g} с не кратен исходному шагу {native_dt:g} с. "
                "Выберите кратный интервал либо отдельно реализуйте ресемплизацию."
            )
        return stride

    sample_stride = to_stride(sample_spacing_seconds, "sample_spacing_seconds")
    window_shift_stride = to_stride(window_shift_seconds, "window_shift_seconds")
    return sample_stride, window_shift_stride, native_dt


def slice_timeseries(
    data: np.ndarray,
    window_points: int,
    sample_spacing_seconds: float,
    window_shift_seconds: float,
) -> List[np.ndarray]:
    """Return windows preserving both original columns (time, concentration).

    Parameters are independent:
      - window_points: number of observations in each window;
      - sample_spacing_seconds: time between observations inside a window;
      - window_shift_seconds: shift of the next window start (controls overlap).
    """
    if window_points < 2:
        raise ValueError("window_points должен быть не меньше 2")

    sample_stride, shift_stride, _ = samples_per_window_step(
        data, sample_spacing_seconds, window_shift_seconds
    )
    offsets = np.arange(window_points, dtype=int) * sample_stride
    last_offset = int(offsets[-1])
    max_start = len(data) - 1 - last_offset
    if max_start < 0:
        return []

    windows: List[np.ndarray] = []
    for start in range(0, max_start + 1, shift_stride):
        windows.append(data[start + offsets, :2].copy())
    return windows


def extract_features(window: np.ndarray) -> Dict[str, float]:
    """Extract simple statistics and derivative summaries from one window."""
    time = window[:, 0]
    concentration = window[:, 1]

    first_derivative = np.gradient(concentration, time)
    second_derivative = np.gradient(first_derivative, time)

    features: Dict[str, float] = {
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
    return features


def build_datasets(
    data_root: Path,
    output_dir: Path,
    window_points: int,
    sample_spacing_seconds: float,
    window_shift_seconds: float,
) -> None:
    if not data_root.exists() or not data_root.is_dir():
        raise FileNotFoundError(f"Папка с расчётами не найдена: {data_root}")

    files = sorted(data_root.rglob("Post*.txt"))
    if not files:
        raise FileNotFoundError(f"В {data_root} не найдены Post*.txt")

    raw_rows: List[Dict[str, object]] = []
    feature_rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    processed_files = 0
    total_windows = 0

    for path in files:
        try:
            metadata = parse_metadata(path, data_root)
            data = read_post_file(path)
            windows = slice_timeseries(
                data,
                window_points=window_points,
                sample_spacing_seconds=sample_spacing_seconds,
                window_shift_seconds=window_shift_seconds,
            )
            if not windows:
                raise ValueError("В файле недостаточно данных для одного фрагмента")

            for window_index, window in enumerate(windows):
                window_id = f"{metadata['source_file']}::window_{window_index:04d}"
                common = {
                    **metadata,
                    "window_id": window_id,
                    "window_index": window_index,
                    "window_start_s": float(window[0, 0]),
                    "window_end_s": float(window[-1, 0]),
                    "window_points": int(len(window)),
                    "sample_spacing_s": float(np.median(np.diff(window[:, 0]))),
                    "window_shift_s": float(window_shift_seconds),
                }

                # Wide format: one row per window, with both time and
                # concentration retained at every selected position.
                raw_row: Dict[str, object] = dict(common)
                for j, (time_value, concentration_value) in enumerate(window):
                    raw_row[f"time_{j:03d}"] = float(time_value)
                    raw_row[f"concentration_{j:03d}"] = float(concentration_value)
                raw_rows.append(raw_row)

                feature_rows.append({**common, **extract_features(window)})
                total_windows += 1

            processed_files += 1
        except Exception as exc:
            skipped.append({"file": str(path), "reason": str(exc)})

    if not raw_rows:
        raise RuntimeError("Не удалось сформировать ни одного окна. Проверьте структуру данных и параметры сегментации.")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_windows.csv"
    feature_path = output_dir / "feature_windows.csv"
    pd.DataFrame(raw_rows).to_csv(raw_path, index=False)
    pd.DataFrame(feature_rows).to_csv(feature_path, index=False)

    if skipped:
        pd.DataFrame(skipped).to_csv(output_dir / "skipped_files.csv", index=False)

    features_df = pd.DataFrame(feature_rows)
    print("\nСБОР ДАННЫХ ЗАВЕРШЁН")
    print(f"Найдено файлов: {len(files)}")
    print(f"Успешно обработано: {processed_files}")
    print(f"Пропущено: {len(skipped)}")
    print(f"Сформировано окон: {total_windows}")
    print(f"Количество точек в окне: {window_points}")
    print(f"Интервал внутри окна: {sample_spacing_seconds:g} с")
    print(f"Сдвиг начала окна: {window_shift_seconds:g} с")
    print(f"Значения m_H: {sorted(features_df['m_H'].unique().tolist())}")
    print(f"Диаметры, мкм: {sorted(features_df['diameter_um'].unique().tolist())}")
    print(f"Сырые окна (время + концентрация): {raw_path}")
    print(f"Таблица признаков: {feature_path}")
    if skipped:
        print(f"Причины пропуска записаны в {output_dir / 'skipped_files.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сегментация Post-файлов и извлечение признаков")
    parser.add_argument("data_root", type=Path, help="Путь к распакованной папке с расчётами")
    parser.add_argument("--output-dir", type=Path, default=Path("processed_data"))
    parser.add_argument("--window-points", type=int, default=DEFAULT_WINDOW_POINTS)
    parser.add_argument("--sample-spacing", type=float, default=DEFAULT_SAMPLE_SPACING_SECONDS,
                        help="Интервал между отсчётами внутри окна, секунды")
    parser.add_argument("--window-shift", type=float, default=DEFAULT_WINDOW_SHIFT_SECONDS,
                        help="Сдвиг начала следующего окна, секунды")
    args = parser.parse_args()

    try:
        build_datasets(
            data_root=args.data_root.resolve(),
            output_dir=args.output_dir.resolve(),
            window_points=args.window_points,
            sample_spacing_seconds=args.sample_spacing,
            window_shift_seconds=args.window_shift,
        )
    except Exception as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
