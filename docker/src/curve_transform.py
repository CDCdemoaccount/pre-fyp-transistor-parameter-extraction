from __future__ import annotations

import numpy as np

from src.settings import CURRENT_FLOOR, N_POINTS, VOLTAGE_GRID_PATH

def resize(
    array: np.ndarray,
    target_len: int,
    target_scaling: np.ndarray | None = None,
) -> np.ndarray:
    """Linearly resample a one-dimensional array to target_len values."""
    values = np.asarray(array, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Curve data must be one-dimensional.")
    if target_len <= 0:
        return np.empty(0, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot resample an empty curve.")
    if target_len == 1:
        return np.array([np.mean(values)], dtype=np.float64)
    if values.size == 1:
        return np.full(target_len, values[0], dtype=np.float64)
    if target_scaling is None or len(target_scaling) != target_len:
        target_scaling = np.linspace(0.0, 1.0, target_len)
    else:
        target_scaling = np.asarray(target_scaling, dtype=np.float64)
    original_scaling = np.linspace(0.0, 1.0, values.size)
    return np.interp(target_scaling, original_scaling, values)

def generate_curves(
    drain_current: np.ndarray,
    gate_voltage: np.ndarray | None = None,
    floor: float = CURRENT_FLOOR,
    target_voltage: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return Id, log10(Id), dId/dVgs, and dlog10(Id)/dVgs on a common grid."""
    current = np.asarray(drain_current, dtype=np.float64)
    if current.ndim != 1 or current.size == 0:
        raise ValueError("Drain current must contain at least one one-dimensional sample.")
    if not np.isfinite(current).all():
        raise ValueError("Drain current samples must be finite.")
    current = np.maximum(current, 0.0)
    if floor <= 0:
        raise ValueError("The current floor must be positive.")

    default_grid: np.ndarray | None = None
    if gate_voltage is None:
        default_grid = np.load(VOLTAGE_GRID_PATH).astype(np.float64)
        if current.size != default_grid.size:
            raise ValueError(
                "gate_voltage is required when drain_current is not on the default grid."
            )
        voltage = default_grid
    else:
        voltage = np.asarray(gate_voltage, dtype=np.float64)
    if voltage.ndim != 1 or voltage.size != current.size:
        raise ValueError("Gate voltage and drain current must be equal-length 1D arrays.")
    if not np.isfinite(voltage).all():
        raise ValueError("Gate voltage samples must be finite.")

    order = np.argsort(voltage, kind="stable")
    voltage = voltage[order]
    current = current[order]
    unique_voltage, starts, counts = np.unique(
        voltage, return_index=True, return_counts=True
    )
    if np.any(counts > 1):
        current = np.add.reduceat(current, starts) / counts
    voltage = unique_voltage

    if target_voltage is None:
        if default_grid is None:
            default_grid = np.load(VOLTAGE_GRID_PATH).astype(np.float64)
        target_grid = default_grid
    else:
        target_grid = np.asarray(target_voltage, dtype=np.float64)
    if target_grid.ndim != 1:
        raise ValueError("Voltage grid must be one-dimensional.")
    if target_grid.size != N_POINTS:
        raise ValueError(
            f"Voltage grid must have {N_POINTS} points, got {target_grid.size}."
        )
    if not np.isfinite(target_grid).all() or np.any(np.diff(target_grid) <= 0):
        raise ValueError("Voltage grid must be finite and strictly increasing.")
    sampled_current = np.interp(target_grid, voltage, current)
    log_current = np.log10(np.maximum(sampled_current, floor))
    return {
        "Id": sampled_current,
        "log10_Id": log_current,
        "dId_dVgs": np.gradient(sampled_current, target_grid),
        "dlog10Id_dVgs": np.gradient(log_current, target_grid),
    }

def to_float_array(
    payload: dict,
    key: str,
    optional: bool = False,
) -> np.ndarray | None:
    lower_map = {str(k).lower(): v for k, v in payload.items()}
    raw = payload.get(key, lower_map.get(key.lower()))
    if raw is None:
        if optional:
            return None
        raise ValueError(f"{key} is required.")
    if not isinstance(raw, list):
        raise ValueError(f"{key} must be a JSON array.")
    if not raw:
        if optional:
            return None
        raise ValueError(f"{key} must not be empty.")
    if any(isinstance(value, bool) for value in raw):
        raise ValueError(f"{key} must contain only numbers.")

    try:
        cleaned = [np.nan if v is None else v for v in raw]
        return np.asarray(cleaned, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must contain only numbers.") from exc