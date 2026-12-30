from __future__ import annotations

import numpy as np

from src.settings import VOLTAGE_GRID_PATH


def input_check(
    id_01: np.ndarray | None,
    vgs_01: np.ndarray | None,
    id_10: np.ndarray | None,
    vgs_10: np.ndarray | None,
) -> None:
    """Validate required drain-current traces and optional gate-voltage grids."""
    voltage_grid = np.load(VOLTAGE_GRID_PATH).astype(np.float64)
    if (
        voltage_grid.ndim != 1
        or voltage_grid.size < 2
        or not np.isfinite(voltage_grid).all()
        or np.any(np.diff(voltage_grid) <= 0)
    ):
        raise ValueError("The default voltage grid is malformed.")

    for label, current, voltage in (
        ("0.1V", id_01, vgs_01),
        ("1.0V", id_10, vgs_10),
    ):
        if current is None:
            raise ValueError(f"id_{label.lower()} is required.")
        if current.ndim != 1 or current.size == 0:
            raise ValueError(
                f"id_{label.lower()} must be a non-empty one-dimensional array."
            )
        if not np.isfinite(current).all():
            raise ValueError(f"id_{label.lower()} samples must all be finite.")

        if voltage is None:
            continue
        if voltage.ndim != 1 or voltage.size != current.size:
            raise ValueError(
                f"vgs_{label.lower()} and id_{label.lower()} must be equal-length "
                "one-dimensional arrays."
            )
        if not np.isfinite(voltage).all():
            raise ValueError(f"vgs_{label.lower()} samples must all be finite.")