"""Frozen Chronos-2: one group per window for multivariate zero-shot (Decision 10),
and univariate-target per-sensor covariate inference for P14."""
import time

import numpy as np
import torch

from tgg.baselines.naive import week_slot

MODEL_ID = "amazon/chronos-2"
H = 12


def assert_frozen(pipeline) -> None:
    """Raise unless every parameter of the Chronos-2 model has requires_grad=False."""
    if any(p.requires_grad for p in pipeline.model.parameters()):
        raise AssertionError("chronos-2 has a trainable parameter")


def load(device: str = "cuda"):
    """Frozen BaseChronosPipeline for amazon/chronos-2."""
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map=device, torch_dtype=torch.float32)
    pipeline.model.eval()
    for p in pipeline.model.parameters():
        p.requires_grad = False
    assert_frozen(pipeline)
    return pipeline


def run(pipeline, windows: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """windows (n, N, L) with NaN at masked steps (Decision 1) -> yhat (n, N, 12), the 0.5 quantile
    (Decision 9). Each window is one multivariate predict() item, so group attention spans exactly
    its N sensors and no others (Decision 10); `batch_size` windows (not sensors) per predict() call."""
    median_idx = list(pipeline.quantiles).index(0.5)
    n, N = windows.shape[0], windows.shape[1]
    out = np.empty((n, N, H), dtype=np.float32)
    for i in range(0, n, batch_size):
        batch = torch.from_numpy(windows[i:i + batch_size].astype(np.float32))
        preds = pipeline.predict(batch, prediction_length=H)   # list of (N, n_quantiles, H) tensors
        for k, p in enumerate(preds):
            out[i + k] = p[:, median_idx, :].to(torch.float32).cpu().numpy()
    return out


def build_covariate_inputs(windows: np.ndarray, ts: np.ndarray, t: np.ndarray,
                           ha_table: np.ndarray | None = None) -> list[dict]:
    """Build Chronos2Pipeline.predict() dict inputs for P14: each (window, sensor) is a univariate
    target item (1-D target -> its own group) with known past (length L) and future (length H)
    covariates: tod_sin, tod_cos, and optionally ha (historical average from training steps only).
    Order is window-major, sensor-minor: index k * N + i corresponds to (windows[k, i], sensor i)."""
    n, N, L = windows.shape
    past_offsets = np.arange(L - 1, -1, -1)
    fut_offsets = np.arange(1, H + 1)
    items: list[dict] = []
    for k in range(n):
        tk = int(t[k])
        past_idx = tk - past_offsets
        fut_idx = tk + fut_offsets
        p_phase = 2.0 * np.pi * (ts[past_idx] % 86400) / 86400.0
        f_phase = 2.0 * np.pi * (ts[fut_idx] % 86400) / 86400.0
        p_sin, p_cos = np.sin(p_phase).astype(np.float32), np.cos(p_phase).astype(np.float32)
        f_sin, f_cos = np.sin(f_phase).astype(np.float32), np.cos(f_phase).astype(np.float32)
        if ha_table is not None:
            p_ha = ha_table[week_slot(ts[past_idx])].astype(np.float32)      # (L, N)
            f_ha = ha_table[week_slot(ts[fut_idx])].astype(np.float32)       # (H, N)
        for i in range(N):
            past_cov = {"tod_sin": p_sin, "tod_cos": p_cos}
            fut_cov = {"tod_sin": f_sin, "tod_cos": f_cos}
            if ha_table is not None:
                past_cov["ha"] = p_ha[:, i]
                fut_cov["ha"] = f_ha[:, i]
            items.append({
                "target": np.asarray(windows[k, i], dtype=np.float32),
                "past_covariates": past_cov,
                "future_covariates": fut_cov,
            })
    return items


def run_with_covariates(pipeline, windows: np.ndarray, ts: np.ndarray, t: np.ndarray,
                        ha_table: np.ndarray | None = None, batch_size: int = 2048,
                        chunk_windows: int = 128) -> np.ndarray:
    """Univariate-target Chronos-2 zero-shot with known past and future covariates (guide §0.9 P14).
    Chunks over windows to bound host RAM; returns (n, N, H) median (0.5 quantile) forecasts."""
    median_idx = list(pipeline.quantiles).index(0.5)
    n, N = windows.shape[0], windows.shape[1]
    out = np.empty((n, N, H), dtype=np.float32)
    t0 = time.time()
    for start in range(0, n, chunk_windows):
        end = min(start + chunk_windows, n)
        items = build_covariate_inputs(windows[start:end], ts, t[start:end], ha_table=ha_table)
        preds = pipeline.predict(items, prediction_length=H, batch_size=batch_size)
        for idx, p in enumerate(preds):
            wk = start + idx // N
            si = idx % N
            out[wk, si] = p[0, median_idx, :].to(torch.float32).cpu().numpy()
        if end == n or ((start // chunk_windows) % 10 == 0):
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            print(f"  chronos2-cov progress: {end}/{n} windows ({elapsed:.1f}s, {rate:.1f} win/s)", flush=True)
    return out


def run_univariate(pipeline, windows: np.ndarray, batch_size: int = 2048,
                   chunk_windows: int = 128) -> np.ndarray:
    """Univariate-target Chronos-2 zero-shot with no covariates (P14 control): each (window, sensor)
    is its own group (1-D target dict), using the same chunked predict() path as run_with_covariates."""
    median_idx = list(pipeline.quantiles).index(0.5)
    n, N = windows.shape[0], windows.shape[1]
    out = np.empty((n, N, H), dtype=np.float32)
    t0 = time.time()
    for start in range(0, n, chunk_windows):
        end = min(start + chunk_windows, n)
        items = [{"target": np.asarray(windows[k, i], dtype=np.float32)}
                 for k in range(start, end) for i in range(N)]
        preds = pipeline.predict(items, prediction_length=H, batch_size=batch_size)
        for idx, p in enumerate(preds):
            wk = start + idx // N
            si = idx % N
            out[wk, si] = p[0, median_idx, :].to(torch.float32).cpu().numpy()
        if end == n or ((start // chunk_windows) % 10 == 0):
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            print(f"  chronos2-uni progress: {end}/{n} windows ({elapsed:.1f}s, {rate:.1f} win/s)", flush=True)
    return out
