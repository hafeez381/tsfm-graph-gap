"""P12 blend baseline (guide §0.9 P12): per-horizon blend of Chronos-Bolt zero-shot and historical average.

Fits 12 weights w_k in [0, 1] (step 0.01) minimizing validation masked MAE over Omega, scores on validation
and test through tgg.eval.harness.score(), and computes paired day-bootstrap differences against mlp-cal,
zero-shot Chronos-Bolt, and historical average across all five populations at 15, 30 and 60 minutes.

Usage:
    PYTHONPATH=src:. .venv/bin/python -m scripts.blend_baseline \
        --val-cache results/kaggle/bolt-l12-val-cache/cache/bolt-L12/val \
        --test-preds /Users/abdulhafeez/Developer/tsfm-graph-gap/results/kaggle/adapter-matrix-bolt-l12/results/bolt-zs-L12/test_preds.npz
"""
import argparse
import json
import os
import time

import numpy as np

from tgg.baselines import blend, naive
from tgg.ckpt import sha256
from tgg.eval import harness, stats
from tgg.gitsha import git_sha

POPS = ("all", "onset", "steady", "graph_hi", "graph_lo")
HORIZONS = (3, 6, 12)


def _load_val_y0(val_cache: str, expected_t: np.ndarray) -> tuple[np.ndarray, dict]:
    """Load validation zero-shot predictions from either a cache dir (t.npy, y0.npy) or a val_preds.npz."""
    if os.path.isdir(val_cache):
        tp, yp = os.path.join(val_cache, "t.npy"), os.path.join(val_cache, "y0.npy")
        t = np.asarray(np.load(tp), dtype=np.int64)
        y0 = np.asarray(np.load(yp), dtype=np.float32)
        src = {"t_sha256": sha256(tp), "y0_sha256": sha256(yp)}
    else:
        z = np.load(val_cache)
        t = z["t"].astype(np.int64)
        y0 = z["yhat"].astype(np.float32)
        src = {"val_preds_sha256": sha256(val_cache)}
    harness.assert_common_targets(t, expected_t)
    return y0, src


def _load_test_y0(test_preds: str, expected_t: np.ndarray) -> tuple[np.ndarray, dict]:
    z = np.load(test_preds)
    t = z["t"].astype(np.int64)
    harness.assert_common_targets(t, expected_t)
    return z["yhat"].astype(np.float32), {"test_preds_sha256": sha256(test_preds)}


def run(
    val_cache: str,
    test_preds: str,
    ds: str = "metr_la",
    data: str = "data",
    results: str = "results",
    out_dir: str | None = None,
    mlp_cal_dir: str | None = None,
    zs_dir: str | None = None,
    ha_dir: str | None = None,
    gwn_dir: str | None = None,
) -> dict:
    out_dir = out_dir or os.path.join(results, "blend-bolt-L12")
    mlp_cal_dir = mlp_cal_dir or os.path.join(results, "adapter-extra", "mlp-cal-bolt-L12-f100-s651")
    zs_dir = zs_dir or os.path.join(results, "adapter-matrix-bolt-L12", "bolt-zs-L12")
    ha_dir = ha_dir or os.path.join(results, f"hist-avg-{ds}")
    gwn_dir = gwn_dir or os.path.join(results, "gwn-L12-f100-s651")

    d = np.load(os.path.join(data, f"{ds}.npz"))
    w = np.load(os.path.join(data, f"{ds}_windows.npz"))
    X, M, ts = d["X"], d["M"], d["ts"]
    train_end = int(w["train_end"])
    t_val, t_test = w["val_t"].astype(np.int64), w["test_t"].astype(np.int64)

    # Historical average fitted strictly on training steps < train_end.
    ha_table = naive.historical_average(X, M, ts, train_end)
    ha_val = naive.predict_ha(ha_table, ts, t_val)
    y0_val, val_src = _load_val_y0(val_cache, t_val)

    y_val, m_val = harness.targets(X, M, t_val)
    keep_val = harness.observed_lookback(M, t_val)
    omega_val = m_val & keep_val[..., None]

    weights, val_mae_blend, val_mae_y0, val_mae_ha = blend.fit_horizon_weights(
        y0_val, ha_val, y_val, omega_val, grid=blend.GRID
    )

    os.makedirs(out_dir, exist_ok=True)
    val_preds_path = os.path.join(out_dir, "val_preds.npz")
    np.savez(val_preds_path, t=t_val, yhat=blend.predict_blend(y0_val, ha_val, weights))
    val_metrics = harness.score(val_preds_path, ds=ds, split="val", data_dir=data)
    del y0_val, ha_val, y_val, m_val, omega_val

    ha_test = naive.predict_ha(ha_table, ts, t_test)
    y0_test, test_src = _load_test_y0(test_preds, t_test)
    test_preds_path = os.path.join(out_dir, "test_preds.npz")
    np.savez(test_preds_path, t=t_test, yhat=blend.predict_blend(y0_test, ha_test, weights))
    test_metrics = harness.score(test_preds_path, ds=ds, split="test", data_dir=data)
    del y0_test, ha_test

    weights_doc = {
        "grid_step": blend.GRID_STEP,
        "horizons": [
            {
                "k": k + 1,
                "minutes": 5 * (k + 1),
                "w_y0": float(weights[k]),
                "w_ha": float(round(1.0 - weights[k], 6)),
                "val_mae_blend": float(val_mae_blend[k]),
                "val_mae_y0": float(val_mae_y0[k]),
                "val_mae_ha": float(val_mae_ha[k]),
            }
            for k in range(len(weights))
        ],
        "weights_y0": [float(x) for x in weights],
    }
    with open(os.path.join(out_dir, "weights.json"), "w") as f:
        json.dump(weights_doc, f, indent=2)

    blend_ds = stats.load(os.path.join(out_dir, "day_sums.npz"))
    refs = {
        "mlp_cal": mlp_cal_dir,
        "bolt_zs": zs_dir,
        "hist_avg": ha_dir,
    }
    paired = {}
    for ref_name, ref_dir in refs.items():
        ds_path = os.path.join(ref_dir, "day_sums.npz")
        if not os.path.exists(ds_path):
            continue
        ref_ds = stats.load(ds_path)
        table = {}
        for pop in POPS:
            table[pop] = {}
            for h in HORIZONS:
                diff, lo, hi = stats.paired_diff(blend_ds, ref_ds, pop=pop, h=h)
                table[pop][f"h{h}"] = {"diff": diff, "lo": lo, "hi": hi}
        paired[f"blend_minus_{ref_name}"] = table

    gap = {}
    gwn_ds_path = os.path.join(gwn_dir, "day_sums.npz")
    zs_ds_path = os.path.join(zs_dir, "day_sums.npz")
    if os.path.exists(gwn_ds_path) and os.path.exists(zs_ds_path):
        gwn_ds = stats.load(gwn_ds_path)
        zs_ds = stats.load(zs_ds_path)
        for pop in ("all", "onset", "graph_hi", "graph_lo"):
            gap[pop] = {f"h{h}": stats.gap_closure(zs_ds, blend_ds, gwn_ds, pop=pop, h=h) for h in HORIZONS}

    sha = git_sha()
    meta = {
        "git_sha": sha,
        "model": "blend-bolt-L12",
        "dataset": ds,
        "trained_params": int(len(weights)),
        "frozen_params": 0,
        "grid_step": blend.GRID_STEP,
        "fit": "validation masked MAE on Omega (HA fitted on training steps only)",
        "inputs": {**val_src, **test_src},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    summary = {
        "git_sha": sha,
        "weights_y0": [float(x) for x in weights],
        "val_mae": {f"h{h}": val_metrics["populations"]["all"][f"mae_h{h}"] for h in HORIZONS},
        "test_mae": {
            pop: {f"h{h}": test_metrics["populations"][pop][f"mae_h{h}"] for h in HORIZONS}
            for pop in POPS
        },
        "paired_diffs": paired,
        "gap_closure_vs_gwn100": gap,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-cache", required=True, help="cache/bolt-L12/val dir (t.npy, y0.npy) or val_preds.npz")
    ap.add_argument("--test-preds", required=True, help="bolt-zs-L12/test_preds.npz")
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out-dir", default=None)
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
