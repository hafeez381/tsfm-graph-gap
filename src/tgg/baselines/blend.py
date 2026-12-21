"""Per-horizon convex blend of zero-shot forecast and historical average (guide §0.9 P12).

For each horizon k = 1..H, y_blend(i, t+k) = w_k * y0(i, t+k) + (1 - w_k) * y_HA(i, t+k) with one
weight w_k in [0, 1] shared across all sensors, chosen on a fixed grid to minimise masked MAE on
validation over the scored set Omega.
"""
import numpy as np

GRID_STEP = 0.01
GRID = np.round(np.linspace(0.0, 1.0, 101), 2)


def fit_horizon_weights(
    y0: np.ndarray,
    ha: np.ndarray,
    y: np.ndarray,
    omega: np.ndarray,
    grid: np.ndarray = GRID,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose one w_k in `grid` per horizon k = 1..H minimizing masked MAE on `omega`.

    Args:
        y0, ha, y: arrays of shape (n, N, H).
        omega: bool mask of shape (n, N, H) defining the scored targets.
        grid: 1-D array of candidate weights in [0, 1].

    Returns:
        weights (H,) float64, val_mae_blend (H,) float64, val_mae_y0 (H,) float64, val_mae_ha (H,) float64.
    """
    if not (y0.shape == ha.shape == y.shape == omega.shape) or y0.ndim != 3:
        raise ValueError(f"expected matching 3-D arrays (n, N, H), got {y0.shape}, {ha.shape}, {y.shape}, {omega.shape}")
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or (grid < 0).any() or (grid > 1).any():
        raise ValueError("grid must be a non-empty 1-D array in [0, 1]")

    H = y0.shape[2]
    weights = np.zeros(H, dtype=np.float64)
    mae_blend = np.zeros(H, dtype=np.float64)
    mae_y0 = np.zeros(H, dtype=np.float64)
    mae_ha = np.zeros(H, dtype=np.float64)

    for h in range(H):
        sel = omega[:, :, h].astype(bool)
        if not sel.any():
            raise ValueError(f"horizon {h + 1} has no scored targets in omega")
        p0 = y0[:, :, h][sel].astype(np.float64)
        ph = ha[:, :, h][sel].astype(np.float64)
        yt = y[:, :, h][sel].astype(np.float64)
        diff = p0 - ph
        base = ph - yt
        mae_y0[h] = float(np.abs(p0 - yt).mean())
        mae_ha[h] = float(np.abs(base).mean())
        best_w, best_mae = float(grid[0]), float("inf")
        for w in grid:
            m = float(np.abs(base + w * diff).mean())
            if m < best_mae:
                best_mae, best_w = m, float(w)
        weights[h] = best_w
        mae_blend[h] = best_mae
    return weights, mae_blend, mae_y0, mae_ha


def predict_blend(y0: np.ndarray, ha: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply per-horizon weights (H,) to y0 and ha of shape (n, N, H) -> float32 (n, N, H)."""
    w = np.asarray(weights, dtype=np.float64)
    if y0.shape != ha.shape or y0.ndim != 3 or w.shape != (y0.shape[2],):
        raise ValueError(f"incompatible shapes: y0={y0.shape}, ha={ha.shape}, weights={w.shape}")
    out = w[None, None, :] * y0.astype(np.float64) + (1.0 - w[None, None, :]) * ha.astype(np.float64)
    return out.astype(np.float32)
