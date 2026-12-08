"""C20 failure analysis (guide C20; §0.9 rows P3, P4, P9, P10) from saved test predictions and attention.

Reads test_preds.npz and alpha_test500.npz of the METR-LA bolt-L12 runs (not in git: fetch them with
`kaggle kernels output <user>/tgg-adapter-matrix-bolt-l12 -p results/kaggle/adapter-matrix-bolt-l12`), or
attn_stats.npz (row statistics on every test window, from scripts.attention_stats) when it exists.
Writes results/failure/{summary.json, per_sensor.csv, lead_times.csv}. A missing input skips only the
parts that need it and is listed under "missing" in summary.json.

Usage: python -m scripts.failure_analysis [--preds results/kaggle/adapter-matrix-bolt-l12/results]
"""
import argparse
import csv
import json
import os

import numpy as np

from tgg.ckpt import sha256
from tgg.eval import failure as fa
from tgg.eval import stats

H60 = 12
ZS, GAT, MLP = "bolt-zs-L12", "gat-bolt-L12-f100-s651", "mlp-bolt-L12-f100-s651"
GWN = ("gwn-L12-f100-s651", "gwn-L12-f25-s651", "gwn-L12-f5-s651")
POPS = ("onset", "steady", "graph_hi", "graph_lo")


def _find(name: str, roots: list[str], file: str) -> str | None:
    for r in roots:
        p = os.path.join(r, name, file)
        if os.path.exists(p):
            return p
    return None


def _src(p: str) -> dict:
    """Where an input came from, without the local home path: kaggle/<kernel output>/... or the repo path."""
    rel = "kaggle/" + p.split("results/kaggle/", 1)[1] if "results/kaggle/" in p else os.path.relpath(p)
    return {"path": rel, "sha256": sha256(p)}


def _mean(x: np.ndarray, sel: np.ndarray) -> dict:
    v = x[sel & np.isfinite(x)]
    return {"mean": float(v.mean()) if v.size else None, "n": int(v.size)}


def run(preds_root: list[str], results: str, data: str, ds: str, out: str) -> dict:
    roots = [*preds_root, results]
    d = np.load(os.path.join(data, f"{ds}.npz"))
    X, M, ts = d["X"], d["M"], d["ts"]
    w = np.load(os.path.join(data, f"{ds}_windows.npz"))
    t = w["test_t"].astype(np.int64)
    P = np.load(os.path.join(data, f"{ds}_populations.npz"))
    g = np.load(os.path.join(data, f"{ds}_graph.npz"))
    nbr, v, gamma = g["nbr"].astype(bool), P["v"], P["gamma"]
    onset, steady = P["onset_test"].astype(bool), P["steady_test"].astype(bool)
    N = X.shape[1]
    pops = {"all": np.ones_like(onset), "onset": onset, "steady": steady,
            "graph_hi": np.broadcast_to(P["graph_hi"].astype(bool), onset.shape),
            "graph_lo": np.broadcast_to(P["graph_lo"].astype(bool), onset.shape)}
    has_nbr = (nbr & ~np.eye(N, dtype=bool)).any(1)
    y, omega = fa.scored_targets(X, M, t)
    day = fa.window_days(ts, t)
    up, down = fa.directions(g["A"])

    summary = {"inputs": {}, "missing": [], "n_test_days": int(len(np.unique(day)))}
    yh = {}
    for run_id in (ZS, GAT, MLP, *GWN):
        p = _find(run_id, roots, "test_preds.npz")
        if p is None:
            summary["missing"].append(f"{run_id}/test_preds.npz")
            continue
        z = np.load(p)
        fa_t = z["t"].astype(np.int64)
        if not np.array_equal(fa_t, t):
            raise AssertionError(f"{p}: window ids differ from the test split")
        yh[run_id] = z["yhat"]
        summary["inputs"][f"{run_id}/test_preds.npz"] = _src(p)

    mae = {r: fa.per_sensor_mae(yh[r], y, omega, pops["all"], H60) for r in yh}
    cols = {"sensor": np.arange(N), "gamma": gamma, "graph_hi": P["graph_hi"], "graph_lo": P["graph_lo"],
            "has_neighbour": has_nbr, "level_gap": fa.level_gap(X, M, int(w["train_end"]), nbr)}

    # Spearman of the per-sensor GAT gain over zero-shot with Gamma_i (prereg: resample sensors, no lonely ones)
    if ZS in yh and GAT in yh:
        gain = mae[ZS] - mae[GAT]
        cols["gat_gain_over_zs_60"] = gain
        rho, lo, hi = stats.spearman_ci(gain[has_nbr], gamma[has_nbr])
        summary["spearman_gat_gain_vs_gamma"] = {"rho": rho, "lo": lo, "hi": hi, "h": H60,
                                                 "n_sensors": int(np.isfinite(gain[has_nbr]).sum())}

    # P4: GAT - MLP per sensor against the level gap, on steady windows and on graph-lo sensors
    if GAT in yh and MLP in yh:
        p4 = {}
        for name, sel, sensors in (("steady_windows", pops["steady"], has_nbr),
                                   ("graph_lo_sensors", pops["all"], has_nbr & P["graph_lo"].astype(bool))):
            dlt = fa.per_sensor_mae(yh[GAT], y, omega, sel, H60) - fa.per_sensor_mae(yh[MLP], y, omega, sel, H60)
            cols[f"gat_minus_mlp_60_{name}"] = dlt
            rho, lo, hi = stats.spearman_ci(dlt[sensors], cols["level_gap"][sensors])
            p4[name] = {"spearman_rho": rho, "lo": lo, "hi": hi, "n_sensors": int(np.isfinite(dlt[sensors]).sum()),
                        "mean_gat_minus_mlp": float(np.nanmean(dlt[sensors]))}
        summary["P4_self_weight_dilution"] = p4

    # Attention: row statistics on every test window if available, else on the 500 saved windows
    attn = None
    pa = _find(GAT, roots, "attn_stats.npz")
    if pa:
        z = np.load(pa)
        attn = {k: z[k] for k in z.files}
        summary["inputs"][f"{GAT}/attn_stats.npz"] = _src(pa)
    else:
        summary["missing"].append(f"{GAT}/attn_stats.npz (attention on every test window; 500 windows used)")
        pa = _find(GAT, roots, "alpha_test500.npz")
        if pa:
            z = np.load(pa)
            ta = z["t"].astype(np.int64)
            obs = (M[ta[:, None] - np.arange(12)[None, :]]).any(1)
            attn = {"t": ta, **fa.attention_row_stats(z["alpha"], fa.attention_mask(nbr, obs), up, down)}
            summary["inputs"][f"{GAT}/alpha_test500.npz"] = _src(pa)
        else:
            summary["missing"].append(f"{GAT}/alpha_test500.npz")

    if attn is not None:
        b = np.searchsorted(t, attn["t"])
        assert np.array_equal(t[b], attn["t"])
        ap = {k: v[b] for k, v in pops.items()}
        aday = day[b]
        ent, sw = attn["rel_entropy"], attn["self"]
        p3 = {k: _mean(ent, s) for k, s in ap.items()}
        p3["n_windows"], p3["n_days"] = int(len(b)), int(len(np.unique(aday)))
        p3["trigger_above_0.95"] = bool(p3["all"]["mean"] > 0.95)
        p3["onset_minus_steady"] = dict(zip(("diff", "lo", "hi"), fa.day_boot_mean_diff(ent, aday, ap["onset"], ap["steady"])))
        summary["P3_attention_entropy"] = p3
        cols["mean_self_weight"] = np.nanmean(np.where(np.isfinite(sw), sw, np.nan), 0)
        summary["self_weight"] = {"mean": float(np.nanmean(sw)), "median_sensor": float(np.nanmedian(cols["mean_self_weight"])),
                                  **{f"mean_{k}": _mean(sw, s)["mean"] for k, s in ap.items() if k != "all"}}
        # P9: upstream share of the directional mass, and its excess over uniform weights
        with np.errstate(divide="ignore", invalid="ignore"):
            share = attn["up"] / (attn["up"] + attn["down"])
        share = np.where(np.isfinite(attn["up_unif"]), share, np.nan)
        excess = share - attn["up_unif"]
        p9 = {"n_windows": int(len(b)), "n_days": int(len(np.unique(aday)))}
        for name, x in (("upstream_share", share), ("excess_over_uniform", excess)):
            p9[name] = {k: _mean(x, ap[k])["mean"] for k in ("all", "onset", "steady")}
            p9[name]["onset_minus_steady"] = dict(zip(("diff", "lo", "hi"),
                                                      fa.day_boot_mean_diff(x, aday, ap["onset"], ap["steady"])))
        summary["P9_upstream_attention"] = p9

    # The 5 events by the frozen rule, then their attention (chosen before any attention is read)
    if ZS in yh:
        err = np.where(omega[:, :, H60 - 1], np.abs(yh[ZS][:, :, H60 - 1] - y[:, :, H60 - 1]), np.nan)
        events = []
        for bi, i in fa.pick_events(err, onset, day, k=5):
            e = {"t": int(t[bi]), "sensor": int(i), "day": int(day[bi]), "zs_abs_err_60": float(err[bi, i])}
            if attn is not None and t[bi] in set(attn["t"].tolist()):
                ai = int(np.searchsorted(attn["t"], t[bi]))
                e.update({"upstream_share": float(share[ai, i]), "uniform_upstream_share": float(attn["up_unif"][ai, i]),
                          "self_weight": float(sw[ai, i]), "rel_entropy": float(ent[ai, i])})
            else:
                e["attention"] = "missing: window not in the attention file"
            events.append(e)
        summary["events_prereg"] = events

    # P10: warning lead time per onset event
    # every onset (notes §5.10), and the sustained ones: below 0.6 v_i for 15 minutes (3 steps)
    p10, rows = {}, None
    for label, steps in (("all_onsets", 1), ("sustained_15min", 3)):
        ev = fa.onset_events(X, M, v, t, min_steps=steps)
        part = {"n_events": int(len(ev))}
        lts = {r: fa.lead_times(yh[r], t, ev, v) for r in (ZS, MLP, GAT, *GWN) if r in yh}
        for r, lt in lts.items():
            fin = np.isfinite(lt)
            part[r] = {"median_lead_min": float(np.median(lt[fin])) if fin.any() else None,
                       "mean_lead_min": float(lt[fin].mean()) if fin.any() else None,
                       "share_never_flagged": float(1 - fin.mean())}
        p10[label] = part
        if rows is None:
            rows = {"tau": ev[:, 0], "sensor": ev[:, 1], **lts}
    summary["P10_lead_time"] = p10

    os.makedirs(out, exist_ok=True)
    for name, c in (("per_sensor.csv", cols), ("lead_times.csv", rows)):
        with open(os.path.join(out, name), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(list(c))
            for vals in zip(*c.values()):
                wr.writerow([f"{x:.6g}" if isinstance(x, (float, np.floating)) else int(x) for x in vals])
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=["results/kaggle/adapter-matrix-bolt-l12/results"], dest="preds_root", nargs="+")
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--out", default="results/failure")
    s = run(**vars(ap.parse_args()))
    print(json.dumps({k: v for k, v in s.items() if k != "inputs"}, indent=2))
