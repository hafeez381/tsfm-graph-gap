"""RQ3 learning curves and cost table (guide C23) from whatever runs exist; missing runs are skipped.

Reads results/**/<model>-f<pct>-s651/{day_sums.npz, meta.json} (adapter runs sit inside
results/adapter-matrix-*/), and writes results/rq3/{learning_curves.csv, paired_vs_gat.csv, cost.csv,
summary.json} and reports/final/figures/rq3_learning_curves.pdf. Every MAE is the 60-min test MAE on P_all
with its 95% day-bootstrap interval (Decision 15). Rerun as jobs land; the summary lists what is missing.

Usage: python -m scripts.rq3 [--results results] [--fig-dir reports/final/figures]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

from tgg.eval import stats

FRACTIONS = (5, 25, 100)
SEED = 651
MODELS = {                                    # run-id prefix -> label
    "gat-bolt-L12": "GAT adapter (L=12)", "mlp-bolt-L12": "MLP adapter (L=12)", "full-bolt-L12": "Full-attention adapter (L=12)",
    "gat-bolt-L288": "GAT adapter (L=288)", "mlp-bolt-L288": "MLP adapter (L=288)", "full-bolt-L288": "Full-attention adapter (L=288)",
    "gwn-L12": "Graph WaveNet", "patchtst-L12": "PatchTST", "ft-bolt-L12": "Full fine-tuning (Bolt)",
}
FLATS = {"bolt-zs-L12": "Zero-shot Chronos-Bolt", "hist-avg-metr_la": "Historical average", "last-value-metr_la": "Last value"}
# Cache-build throughput (windows/s on a T4) for the adapter's share of the cache (RD D9): the "timing" of
# scripts.build_cache in the job J6 log (tgg-adapter-matrix-bolt-l12, 1007 windows in 14.6 s).
# shortcut: the L=288 rate is unknown here; add it from job J7's log when its rows are reported.
CACHE_RATE = {"bolt-L12": 69.1}


def _run_dir(results: str, run: str) -> str | None:
    """The run's folder; a copy inside results/adapter-matrix-* wins over an older one elsewhere."""
    hits = sorted((p for p in glob.glob(os.path.join(results, "**", run, "day_sums.npz"), recursive=True)
                   if f"{os.sep}kaggle{os.sep}" not in p),          # raw Kaggle downloads are not results
                  key=lambda p: ("adapter-matrix" not in p, p))
    return os.path.dirname(hits[0]) if hits else None


def _all_only(ds: dict) -> dict:
    """The P_all slice: GWN 100% and 25% were scored before the populations existed (P_all only)."""
    p = ds["populations"].index("all")
    return {"days": ds["days"], "populations": ["all"], **{k: ds[k][[p]] for k in ("abs", "sq", "cnt")}}


def _mae_ci(ds: dict, h: int = 12) -> tuple[float, float, float]:
    w = stats._draws(len(ds["days"]), stats.N_BOOT, stats.SEED)
    m, d = stats._mae_draws(ds, "all", h, w)
    return (float(m), *stats._interval(d))


def run(results: str, fig_dir: str, data: str = "data") -> dict:
    out = os.path.join(results, "rq3")
    os.makedirs(out, exist_ok=True)
    win = np.load(os.path.join(data, "metr_la_windows.npz"))
    n_train, n_eval = len(win["train_t"]), len(win["val_t"]) + len(win["test_t"])
    curves, cost, paired, missing, loaded = [], [], [], [], {}
    for prefix, label in MODELS.items():
        for f in FRACTIONS:
            run_id = f"{prefix}-f{f}-s{SEED}"
            d = _run_dir(results, run_id)
            if d is None:
                missing.append(run_id)
                continue
            loaded[run_id] = _all_only(stats.load(os.path.join(d, "day_sums.npz")))
            mae, lo, hi = _mae_ci(loaded[run_id])
            curves.append({"model": prefix, "label": label, "fraction_pct": f, "mae60": mae, "lo": lo, "hi": hi,
                           "source": os.path.relpath(d, results)})
            mp = os.path.join(d, "meta.json")
            meta = json.load(open(mp)) if os.path.exists(mp) else {}
            cache = prefix.split("-", 1)[1] if prefix.split("-")[0] in ("gat", "mlp", "full") else None
            cache_s = None
            if cache:
                rate = CACHE_RATE.get(cache)
                cache_s = (round(f / 100 * n_train) + n_eval) / rate if rate else None
            train_s = meta.get("wall_seconds")
            cost.append({"run": run_id, "trained_params": meta.get("trained_params"), "frozen_params": meta.get("frozen_params"),
                         "train_wall_s": train_s, "cache_share_s": None if cache_s is None else round(cache_s, 1),
                         "total_gpu_s": None if train_s is None or (cache and cache_s is None) else round(train_s + (cache_s or 0), 1),
                         "reportable": bool(train_s is not None and (not cache or cache_s is not None))})
    flats = {}
    for run_id, label in FLATS.items():
        p = os.path.join(results, run_id, "day_sums.npz")
        if os.path.exists(p):
            flats[run_id] = (label, *_mae_ci(stats.load(p)))
        else:
            missing.append(run_id)

    for f in FRACTIONS:                       # GAT adapter (L=12) minus each trained baseline, same fraction
        gat = loaded.get(f"gat-bolt-L12-f{f}-s{SEED}")
        for prefix in ("gwn-L12", "patchtst-L12", "ft-bolt-L12", "mlp-bolt-L12", "full-bolt-L12"):
            other = loaded.get(f"{prefix}-f{f}-s{SEED}")
            if gat is not None and other is not None:
                diff, lo, hi = stats.paired_diff(gat, other, "all", 12)
                paired.append({"fraction_pct": f, "gat_minus": prefix, "diff": diff, "lo": lo, "hi": hi})

    for name, rows in (("learning_curves.csv", curves), ("cost.csv", cost), ("paired_vs_gat.csv", paired)):
        with open(os.path.join(out, name), "w", newline="") as fh:
            if rows:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)

    # H4 (guide §4.1): at 5%, the GAT adapter's 60-min MAE is below Graph WaveNet's at 5%
    h4 = next((p for p in paired if p["fraction_pct"] == 5 and p["gat_minus"] == "gwn-L12"), None)
    summary = {"missing": missing, "n_curve_points": len(curves),
               "flat_lines": {k: {"label": v[0], "mae60": v[1], "lo": v[2], "hi": v[3]} for k, v in flats.items()},
               "H4": None if h4 is None else {**h4, "supported": h4["hi"] < 0}}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    if curves:
        summary["figure"] = _figure(curves, flats, fig_dir)
    return summary


def _figure(curves: list[dict], flats: dict, fig_dir: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.0))
    for prefix in MODELS:
        pts = sorted((c for c in curves if c["model"] == prefix), key=lambda c: c["fraction_pct"])
        if not pts:
            continue
        x = [c["fraction_pct"] for c in pts]
        y = np.array([c["mae60"] for c in pts])
        err = np.array([[c["mae60"] - c["lo"] for c in pts], [c["hi"] - c["mae60"] for c in pts]])
        ax.errorbar(x, y, yerr=err, marker="o", ms=3, lw=1, capsize=2, label=pts[0]["label"],
                    ls="--" if "L288" in prefix else "-")
    for i, (label, m, _, _) in enumerate(flats.values()):
        ax.axhline(m, color=str(0.3 + 0.2 * i), lw=0.8, ls=":", label=label)
    lo, hi = ax.get_ylim()                                             # axhline does not widen the limits
    ax.set_ylim(min([lo] + [v[1] for v in flats.values()]) - 0.1, max([hi] + [v[1] for v in flats.values()]) + 0.1)
    ax.set_xscale("log")
    ax.set_xticks(FRACTIONS, [f"{f}%" for f in FRACTIONS])
    ax.set_xlabel("Training fraction")
    ax.set_ylabel("60-min test MAE (mph)")
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    path = os.path.join(fig_dir, "rq3_learning_curves.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None}, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--fig-dir", default="reports/final/figures")
    ap.add_argument("--data", default="data")
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
