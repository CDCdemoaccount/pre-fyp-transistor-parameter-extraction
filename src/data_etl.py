from __future__ import annotations

import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.curve_transform import generate_curves
from src.label_transform import fit_transform_labels
from src.settings import (
    CURVE_NAMES,
    FEATURE_COLUMNS,
    LABELS,
    N_POINTS,
    PROCESSED_DATA_PATH,
    RAW_DATA_DIR,
    SCALER_DIR,
    VDS_VALUES,
    VOLTAGE_GRID_PATH,
)


def read_iv_curve(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read, validate, sort, and de-duplicate an IV curve CSV."""
    voltages: list[float] = []
    currents: list[float] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        for line_number, row in enumerate(reader, start=2):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) < 2:
                raise ValueError(f"{path}:{line_number} has fewer than two columns.")
            try:
                voltage, current = float(row[0]), float(row[1])
            except ValueError as error:
                raise ValueError(f"{path}:{line_number} contains non-numeric data.") from error
            if not np.isfinite(voltage) or not np.isfinite(current):
                raise ValueError(f"{path}:{line_number} contains non-finite curve data.")
            voltages.append(voltage)
            currents.append(current)

    if len(voltages) < 2:
        raise ValueError(f"{path} has fewer than two finite curve samples.")
    voltage_array = np.asarray(voltages, dtype=np.float64)
    current_array = np.asarray(currents, dtype=np.float64)
    current_array = np.maximum(current_array, 0.0)

    order = np.argsort(voltage_array, kind="stable")
    voltage_array = voltage_array[order]
    current_array = current_array[order]
    unique_voltage, starts, counts = np.unique(
        voltage_array, return_index=True, return_counts=True
    )
    if unique_voltage.size < 2:
        raise ValueError(f"{path} has fewer than two distinct gate-voltage samples.")
    current_array = np.add.reduceat(current_array, starts) / counts
    return unique_voltage, current_array


def read_labels(path: str | Path) -> np.ndarray:
    """Load all required simulation parameters from the key=value variables file."""
    values: dict[str, float] = {}
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, raw_value = line.split("=", 1)
            key = key.strip()
            if key not in LABELS:
                continue
            try:
                value = float(raw_value.strip())
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number} has an invalid value for {key}."
                ) from error
            if not np.isfinite(value):
                raise ValueError(f"{path}:{line_number} has a non-finite value for {key}.")
            values[key] = value

    missing = [key for key in LABELS if key not in values]
    if missing:
        raise ValueError(f"{path} is missing required labels: {', '.join(missing)}.")
    return np.asarray([values[key] for key in LABELS], dtype=np.float64)


def process_device(
    device_dir: Path,
    voltage_grid: np.ndarray,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Create the fixed-length feature tensor and raw labels for one device."""
    feature_parts: list[np.ndarray] = []
    for vds in VDS_VALUES:
        curve_path = device_dir / f"IdVg_Vds={vds[:-1]}.csv"
        gate_voltage, current = read_iv_curve(curve_path)
        curves = generate_curves(
            current,
            gate_voltage=gate_voltage,
            target_voltage=voltage_grid,
        )
        feature_parts.extend(curves[name] for name in CURVE_NAMES)

    features = np.concatenate(feature_parts)
    if features.size != len(FEATURE_COLUMNS) or not np.isfinite(features).all():
        raise ValueError(f"{device_dir} produced malformed or non-finite feature data.")
    labels = read_labels(device_dir / "variables.csv")
    return device_dir.name, features, labels


def run_etl(
    raw_dir: str | Path = RAW_DATA_DIR,
    output_path: str | Path = PROCESSED_DATA_PATH,
    scaler_dir: str | Path = SCALER_DIR,
    max_workers: int | None = None,
) -> Path:
    """Clean raw device folders and write a scaled-label Parquet training table."""
    raw_path = Path(raw_dir)
    output = Path(output_path)
    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")
    voltage_grid = np.load(VOLTAGE_GRID_PATH).astype(np.float64)
    if voltage_grid.ndim != 1 or voltage_grid.size != N_POINTS:
        raise ValueError(f"{VOLTAGE_GRID_PATH} must contain {N_POINTS} voltage values.")
    if not np.isfinite(voltage_grid).all() or np.any(np.diff(voltage_grid) <= 0):
        raise ValueError("The default voltage grid must be finite and strictly increasing.")

    device_dirs = sorted(path for path in raw_path.iterdir() if path.is_dir())
    if not device_dirs:
        raise ValueError(f"No device directories were found in {raw_path}.")
    worker_count = max_workers or min(8, os.cpu_count() or 1)
    if worker_count <= 0:
        raise ValueError("max_workers must be positive.")

    accepted: list[tuple[str, np.ndarray, np.ndarray]] = []
    rejected: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = executor.map(
            lambda directory: _process_device_with_errors(directory, voltage_grid),
            device_dirs,
        )
        for result in results:
            if isinstance(result, Exception):
                rejected.append((result.args[0], result.args[1]))
            else:
                accepted.append(result)

    if not accepted:
        raise ValueError("No valid devices remain after cleaning the raw data.")
    rejected_path = output.parent / "rejected_devices.csv"
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    with rejected_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID", "reason"))
        writer.writerows(rejected)
    if rejected:
        print(
            f"Rejected {len(rejected)} of {len(device_dirs)} devices; "
            f"see {rejected_path} for reasons."
        )

    identifiers = [row[0] for row in accepted]
    feature_matrix = np.stack([row[1] for row in accepted])
    raw_labels = np.stack([row[2] for row in accepted])
    scaled_labels = fit_transform_labels(
        raw_labels,
        label_names=LABELS,
        scaler_dir=scaler_dir,
    )

    frame = pd.DataFrame(feature_matrix, columns=FEATURE_COLUMNS)
    frame.insert(0, "ID", identifiers)
    for index, label in enumerate(LABELS):
        frame[label] = scaled_labels[:, index]

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False, engine="pyarrow", compression="zstd")
    print(
        f"Saved {len(frame):,} devices ({len(FEATURE_COLUMNS)} curve features, "
        f"{len(LABELS)} scaled labels) to {output}"
    )
    print(f"Saved inverse label scalers to {Path(scaler_dir).resolve()}")
    return output


def _process_device_with_errors(
    device_dir: Path,
    voltage_grid: np.ndarray,
) -> tuple[str, np.ndarray, np.ndarray] | Exception:
    try:
        return process_device(device_dir, voltage_grid)
    except (OSError, ValueError, csv.Error) as error:
        return _DeviceProcessingError(device_dir.name, str(error))


class _DeviceProcessingError(Exception):
    def __init__(self, device_id: str, reason: str) -> None:
        super().__init__(device_id, reason)


def main() -> None:
    run_etl()


if __name__ == "__main__":
    main()
