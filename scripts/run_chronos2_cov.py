"""Zero-shot Chronos-2 with known past and future covariates on METR-LA test, L=12 (guide §0.9 P14).

Run A (tod): univariate target per sensor + past/future sin/cos time-of-day -> chronos2-cov-tod-L12
Run B (todha): Run A + historical-average forecast (fitted on training steps only) -> chronos2-cov-todha-L12
Optional --also-zs: also runs plain multivariate chronos2-zs-L12 scored on all 5 populations.
"""
import argparse
import json
import os
import time

import numpy as np

from scripts.build_cache_chronos2 import _windows_array
from tgg.baselines.naive import historical_average
from tgg.eval.harness import score
from tgg.gitsha import git_sha
from tgg.seed import GLOBAL_SEED, seed_everything
from tgg.tsfm import chronos2


def run_cov(pipeline, X: np.ndarray, M: np.ndarray, ts: np.ndarray, train_end: int, test_t: np.ndarray,
            L: int, ds: str, data_dir: str, results: str, runs: tuple[str, ...] = ("tod", "todha"),
            also_zs: bool = False, batch_size: int = 2048, chunk_windows: int = 128) -> dict:
    win = _windows_array(X, M, test_t, L)
    sha = git_sha()
    out = {}

    if also_zs:
        t0 = time.time()
        print("=== chronos2-zs-L12 (5-population rescore) ===", flush=True)
        yhat = chronos2.run(pipeline, win, batch_size=32)
        run_id = f"chronos2-zs-L{L}"
        run_dir = os.path.join(results, run_id)
        os.makedirs(run_dir, exist_ok=True)
        preds_path = os.path.join(run_dir, "test_preds.npz")
        np.savez(preds_path, t=test_t, yhat=yhat)
        metrics = score(preds_path, ds, "test", data_dir)
        meta = {"git_sha": sha, "run_id": run_id, "ds": ds, "L": L, "covariates": "none",
                "group": "multivariate_per_window", "wall_seconds": round(time.time() - t0, 2)}
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        out[run_id] = {"meta": meta, "test_metrics": metrics}

    ha_table = historical_average(X, M, ts, int(train_end)) if "todha" in runs else None
    for name in runs:
        if name not in ("tod", "todha", "uni"):
            raise ValueError(f"unknown run {name!r}, expected 'tod', 'todha', or 'uni'")
        t0 = time.time()
        run_id = f"chronos2-uni-L{L}" if name == "uni" else f"chronos2-cov-{name}-L{L}"
        print(f"=== {run_id} ===", flush=True)
        if name == "uni":
            yhat = chronos2.run_univariate(pipeline, win, batch_size=batch_size, chunk_windows=chunk_windows)
        else:
            yhat = chronos2.run_with_covariates(
                pipeline, win, ts, test_t,
                ha_table=ha_table if name == "todha" else None,
                batch_size=batch_size, chunk_windows=chunk_windows,
            )
        run_dir = os.path.join(results, run_id)
        os.makedirs(run_dir, exist_ok=True)
        preds_path = os.path.join(run_dir, "test_preds.npz")
        np.savez(preds_path, t=test_t, yhat=yhat)
        metrics = score(preds_path, ds, "test", data_dir)
        meta = {"git_sha": sha, "run_id": run_id, "ds": ds, "L": L,
                "covariates": "none" if name == "uni" else name,
                "group": "univariate_per_sensor",
                "ha_fit_end": int(train_end) if name == "todha" else None,
                "wall_seconds": round(time.time() - t0, 2)}
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        out[run_id] = {"meta": meta, "test_metrics": metrics}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--L", type=int, default=12, dest="L_")
    ap.add_argument("--runs", default="tod,todha")
    ap.add_argument("--also-zs", action="store_true", dest="also_zs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/final-extras")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=2048, dest="batch_size")
    ap.add_argument("--chunk-windows", type=int, default=128, dest="chunk_windows")
    a = ap.parse_args()

    seed_everything(GLOBAL_SEED)
    d = np.load(os.path.join(a.data, f"{a.ds}.npz"))
    w = np.load(os.path.join(a.data, f"{a.ds}_windows.npz"))
    pipeline = chronos2.load(a.device)
    res = run_cov(pipeline, d["X"], d["M"], d["ts"], int(w["train_end"]), w["test_t"],
                  a.L_, a.ds, a.data, a.results, runs=tuple(a.runs.split(",")),
                  also_zs=a.also_zs, batch_size=a.batch_size, chunk_windows=a.chunk_windows)
    print(json.dumps(res, indent=2, default=str))
