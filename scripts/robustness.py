"""Robustness tests (guide C19, RQ4, job J5) and the P7 blind windows, inference only.

For the GAT and MLP adapters (100%, bolt-L12) and Graph WaveNet (100%), every setting of Decision 16 with
three draws: results/robust/<model>/<setting>-<draw>/test_preds.npz, scored on the sensors still reporting,
against the 0% predictions scored on the same sensors. Writes results/rq4/summary.json.

Usage: python -m scripts.robustness --mode smoke
       python -m scripts.robustness --mode full --gat-ckpt .../gat/best.pt --mlp-ckpt .../mlp/best.pt \
           --gwn-ckpt .../gwn/best.pt --cache-root cache --data data --results results
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from tgg.adapter.data import CacheDataset
from tgg.adapter.model import Adapter, combine_mask, masks
from tgg.adapter.train import _collate
from tgg.baselines import gwn, naive
from tgg.data import windows
from tgg.eval import robustness as rb
from tgg.eval import stats
from tgg.eval.harness import score
from tgg.gitsha import git_sha
from tgg.seed import GLOBAL_SEED, seed_everything

H = 12
TOL_MPH = 1e-3                                                     # C19 check 1
REF = {"gat": "results/adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651/metrics.json",
       "mlp": "results/adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651/metrics.json",
       "gwn": "results/gwn-L12-f100-s651/metrics.json"}
KEYS = ("mae_h3", "mae_h6", "mae_h12", "mae_avg")


# ---------- predictions ----------

def adapter_preds(model: Adapter, mask: torch.Tensor, cache_dir: str, X, M, device, fallback=None,
                  noise_on: np.ndarray | None = None, ids=None, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(t, yhat) over the test cache. fallback = (y0_ha (n_all, N, H) indexed by cache position, s (N,))
    replaces y0 and s of sensors whose lookback is empty (P7). noise_on (N,) replaces those sensors'
    h, y0 and s with noise (the C19 bit-identity check)."""
    ds = CacheDataset(cache_dir, "test", X, M, ids)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=_collate)
    model.eval()
    gen = torch.Generator().manual_seed(GLOBAL_SEED)
    t_all, out, pos = [], [], 0
    with torch.no_grad():
        for b in loader:
            n = len(b["t"])
            if fallback is not None:
                y0_ha, s_mean = fallback
                empty = ~b["obs"]
                b["y0"] = torch.where(empty[..., None], torch.from_numpy(y0_ha[pos:pos + n]), b["y0"])
                b["s"] = torch.where(empty, torch.from_numpy(s_mean)[None, :], b["s"])
            if noise_on is not None:
                j = torch.from_numpy(noise_on)
                for k in ("h", "y0", "s"):
                    b[k][:, j] = 100 * torch.randn(b[k][:, j].shape, generator=gen)
            b = {k: v.to(device) for k, v in b.items()}
            yhat, _ = model(b["h"], b["y0"], b["s"], combine_mask(mask, b["obs"]))
            t_all.append(b["t"].cpu().numpy())
            out.append(yhat.cpu().numpy())
            pos += n
    return np.concatenate(t_all), np.concatenate(out)


def gwn_preds(model, edge_index, edge_weight, scaler, X_filled, tod, t, noise_on=None,
              batch: int = 64, dtype=torch.float32) -> np.ndarray:
    """(n, N, H) Graph WaveNet forecast; noise_on (N,) replaces those sensors' inputs with noise.
    dtype float64 (with a float64 model) is for the bit-identity check only."""
    rng = np.random.default_rng(GLOBAL_SEED)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(t), batch):
            x = gwn.make_input(X_filled, tod, t[i:i + batch], scaler)
            if noise_on is not None:
                x[:, :, noise_on, :] = rng.normal(0, 100, x[:, :, noise_on, :].shape)
            out.append(gwn.predict(model, edge_index, edge_weight, torch.from_numpy(x).to(dtype), scaler).cpu().numpy())
    return np.concatenate(out)


def _edges(A: np.ndarray, device):
    from tsl.ops.connectivity import adj_to_edge_index
    ei, ew = adj_to_edge_index(torch.from_numpy(A))
    return ei.to(device), ew.to(device)


# ---------- scoring ----------

def _save_score(run_dir: str, t, yhat, ds, data_dir, **kw) -> dict:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "test_preds.npz")
    np.savez(path, t=t, yhat=yhat.astype(np.float32))
    return score(path, ds, "test", data_dir, **kw)


def _mae(metrics: dict) -> dict:
    row = metrics["populations"]["all"]
    return {k: row.get(k) for k in KEYS}


def _check_zero(base: dict, ref_path: str) -> dict:
    ref = json.load(open(ref_path))["populations"]["all"]
    diff = max(abs(base["populations"]["all"][k] - ref[k]) for k in KEYS)
    return {"reference": ref_path, "max_abs_diff_mph": diff, "pass": bool(diff <= TOL_MPH)}


# ---------- smoke data and models ----------

def _smoke(cache_root: str, ds: str):
    from scripts.train_adapter import SMOKE_T, _synthetic_data_and_graph, make_fake_cache
    d, nbr = _synthetic_data_and_graph()
    X, M = d["X"], d["M"]
    M[500:530, :3] = 0                                              # a gap, so P_blind is not empty
    X = X * M
    w = windows.make(SMOKE_T, L_long=288, H=H)
    data_dir = os.path.join(cache_root, "_smoke_data_robust")
    os.makedirs(data_dir, exist_ok=True)
    ts = (1_330_000_000 + 300 * np.arange(SMOKE_T)).astype(np.int64)
    tod = ((np.arange(SMOKE_T) % 288) / 288).astype(np.float32)
    np.savez(os.path.join(data_dir, f"{ds}.npz"), X=X, M=M, X_filled=X, tod=tod, ts=ts)
    np.savez(os.path.join(data_dir, f"{ds}_windows.npz"), **w)
    np.savez(os.path.join(data_dir, f"{ds}_graph.npz"), nbr=nbr, A=(nbr & ~np.eye(len(nbr), dtype=bool)).astype(np.float32))
    cache_dir = os.path.join(cache_root, "_smoke_robust_cache")
    make_fake_cache(cache_dir, X, M, w)
    return data_dir, cache_dir


def _adapter(ckpt: str | None, device) -> Adapter:
    model = Adapter()
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:                                                          # smoke: a non-zero head, so outputs move
        torch.nn.init.normal_(model.Wg.weight, std=0.1)
    return model.to(device)


# ---------- run ----------

def run(mode: str, ds: str, data: str, cache_root: str, cache_name: str, results: str, gat_ckpt, mlp_ckpt,
        gwn_ckpt, device=None, gwn_ref=None) -> dict:
    t0 = time.time()
    seed_everything(GLOBAL_SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "smoke":
        data_dir, cache_dir = _smoke(cache_root, ds)
    else:
        data_dir, cache_dir = data, os.path.join(cache_root, cache_name)
        if not (gat_ckpt and mlp_ckpt and gwn_ckpt):
            raise SystemExit("--mode full needs --gat-ckpt, --mlp-ckpt and --gwn-ckpt")
    d = np.load(os.path.join(data_dir, f"{ds}.npz"))
    w = np.load(os.path.join(data_dir, f"{ds}_windows.npz"))
    g = np.load(os.path.join(data_dir, f"{ds}_graph.npz"))
    X, M, X_filled, tod, ts = d["X"], d["M"], d["X_filled"], d["tod"], d["ts"]
    nbr, A, t = g["nbr"], g["A"], w["test_t"].astype(np.int64)
    N, train_end = X.shape[1], int(w["train_end"])
    out_root = os.path.join(results, "robust")

    adapters = {"gat": _adapter(gat_ckpt, device), "mlp": _adapter(mlp_ckpt, device)}
    base_masks = {v: masks(torch.from_numpy(nbr).to(device))[v] for v in adapters}
    gwn_model, ei, ew = gwn.build(N, A, None, device)
    if gwn_ckpt:
        gwn_model.load_state_dict(torch.load(gwn_ckpt, map_location=device))
    scaler = gwn.Scaler.fit(X_filled, train_end)

    def predict(model_name: str, item: dict | None, noise_on=None, ids=None):
        """(t, yhat) for one model under one (setting, draw); item None is the 0% setting."""
        dropped = item.get("dropped") if item else None
        if model_name in adapters:
            mask = base_masks[model_name]
            if dropped is not None:
                mask = rb.adapter_mask(mask, dropped)
            elif item is not None and model_name == "gat":
                mask = masks(torch.from_numpy(item["nbr"]).to(device))["gat"]
            return adapter_preds(adapters[model_name], mask, cache_dir, X, M, device, noise_on=noise_on, ids=ids)
        tt = t if ids is None else ids
        if dropped is not None:
            return tt, gwn_preds(rb.GWNMasked(gwn_model, dropped), ei, ew, scaler, X_filled, tod, tt, noise_on)
        if item is not None:
            return tt, gwn_preds(gwn_model, *_edges(rb.remove_pairs(A, item["removed"]), device), scaler,
                                 X_filled, tod, tt, noise_on)
        return tt, gwn_preds(gwn_model, ei, ew, scaler, X_filled, tod, tt, noise_on)

    models = ("gat", "mlp", "gwn")
    summary = {"git_sha": git_sha(), "mode": mode, "seed": rb.SEED, "n_draws": rb.N_DRAWS, "checks": {},
               "settings": {}}

    # 0% predictions; the C19 check that the masking path changes nothing at 0%.
    base, base_pred = {}, {}
    for mname in models:
        tt, yhat = predict(mname, None)
        base_pred[mname] = (tt, yhat)
        base[mname] = _save_score(os.path.join(out_root, mname, "base"), tt, yhat, ds, data_dir)
    zs_path = os.path.join(out_root, "zs", "base")
    zs_t, zs_y = adapter_preds_y0(cache_dir, X, M)
    base["zs"] = _save_score(zs_path, zs_t, zs_y, ds, data_dir)
    ref = {**REF, **({"gwn": gwn_ref} if gwn_ref else {})}
    summary["checks"]["zero_pct"] = {m: (_check_zero(base[m], ref[m]) if mode == "full" else
                                         {"max_abs_diff_mph": 0.0, "pass": True, "reference": "smoke: none"})
                                     for m in models}
    all_draws = rb.draws(N, nbr)
    # C19 check 3 on the first dropout draw: noise in dropped inputs leaves reported outputs bit-identical.
    first = next(it for it in all_draws if it["kind"] == "drop")
    ids = t[: min(64, len(t))]
    kept0, bit = ~first["dropped"], {}
    for mname in ("gat", "gwn"):
        _, clean = predict(mname, first, ids=ids)
        _, noisy = predict(mname, first, noise_on=first["dropped"], ids=ids)
        bit[mname] = bool(np.array_equal(clean[:, kept0], noisy[:, kept0]))
    # On CUDA, DiffConv's scatter_add_ uses non-deterministic GPU atomicAdd (~1e-6 mph in float32, ~1e-15 in
    # float64) and float32 convolutions round differently across dropped inputs; run Graph WaveNet's exact
    # bit-identity checks on CPU in float64 (64 windows), and report the device float32 max diff beside them.
    bit["gwn_float32_max_abs_diff_mph"] = float(np.abs(clean - noisy)[:, kept0].max())
    m64 = copy.deepcopy(gwn_model).cpu().double()
    ei64, ew64 = ei.cpu(), ew.cpu().double()
    y_plain64 = gwn_preds(m64, ei64, ew64, scaler, X_filled, tod, ids, dtype=torch.float64)
    y_wrap64 = gwn_preds(rb.GWNMasked(m64, np.zeros(N, dtype=bool)), ei64, ew64, scaler, X_filled, tod, ids,
                         dtype=torch.float64)
    summary["checks"]["gwn_wrapper_identity"] = bool(np.array_equal(y_wrap64, y_plain64))
    g64 = rb.GWNMasked(m64, first["dropped"])
    c64, n64 = (gwn_preds(g64, ei64, ew64, scaler, X_filled, tod, ids, nz, dtype=torch.float64)
                for nz in (None, first["dropped"]))
    bit["gwn"] = bool(np.array_equal(c64[:, kept0], n64[:, kept0]))
    summary["checks"]["noise_in_dropped_bit_identical"] = bit

    loaded = {}
    mlp_edge_max = 0.0
    for item in all_draws:
        tag = f"{item['setting']}-{item['draw']}"
        kept = ~item["dropped"] if item["kind"] == "drop" else None
        row = loaded.setdefault(item["setting"], {"kind": item["kind"], "frac": item["frac"], "draws": []})
        dr = {"draw": item["draw"]}
        if kept is not None:
            dr["n_dropped"] = int(item["dropped"].sum())
        else:
            dr["n_edges_removed"] = int(len(item["removed"]))
        for mname in models:
            tt, yhat = predict(mname, item)
            rdir = os.path.join(out_root, mname, tag)
            m_set = _save_score(rdir, tt, yhat, ds, data_dir, sensors=kept)
            bdir = os.path.join(out_root, mname, "base")
            m_base = score(os.path.join(bdir, "test_preds.npz"), ds, "test", data_dir, sensors=kept,
                           tag=f"{tag}_") if kept is not None else base[mname]
            rise = {k: m_set["populations"]["all"][k] - m_base["populations"]["all"][k] for k in KEYS}
            dr[mname] = {"mae": _mae(m_set), "mae_base": _mae(m_base), "rise": rise,
                         "set_sums": os.path.join(rdir, "day_sums.npz"),
                         "base_sums": os.path.join(bdir, f"{tag}_day_sums.npz" if kept is not None else "day_sums.npz")}
            if mname == "mlp" and item["kind"] == "edge":
                mlp_edge_max = max(mlp_edge_max, max(abs(v) for v in rise.values()))
        if kept is not None:                                       # zero-shot: unaffected by construction
            dr["zs"] = {"mae": _mae(score(os.path.join(zs_path, "test_preds.npz"), ds, "test", data_dir,
                                          sensors=kept, tag=f"{tag}_"))}
        row["draws"].append(dr)
        print(f"{tag}: " + " ".join(f"{m} rise60={dr[m]['rise']['mae_h12']:+.4f}" for m in models), flush=True)
    summary["checks"]["mlp_unchanged_under_edge_removal"] = {"max_abs_rise_mph": mlp_edge_max,
                                                             "pass": bool(round(mlp_edge_max, 6) == 0)}

    for name, row in loaded.items():
        for mname in models:
            row[f"{mname}_mean_rise"] = {k: float(np.mean([dr[mname]["rise"][k] for dr in row["draws"]])) for k in KEYS}
        for a, b in (("gat", "gwn"), ("gat", "mlp")):
            pairs = [tuple(stats.load(dr[x][s]) for x, s in ((a, "set_sums"), (a, "base_sums"),
                                                             (b, "set_sums"), (b, "base_sums")))
                     for dr in row["draws"]]
            row[f"rise_diff_{a}_minus_{b}"] = {k: dict(zip(("diff", "lo", "hi"), stats.rise_diff(pairs, h=h)))
                                               for k, h in (("h12", 12), ("avg", "avg"))}
    summary["settings"] = loaded

    summary["blind"] = _blind(adapters, base_masks, cache_dir, X, M, ts, t, nbr, train_end, out_root,
                              ds, data_dir, device)
    summary["wall_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(results, "rq4"), exist_ok=True)
    with open(os.path.join(results, "rq4", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary


def adapter_preds_y0(cache_dir: str, X, M) -> tuple[np.ndarray, np.ndarray]:
    """The zero-shot forecast y0 straight from the test cache."""
    from tgg.tsfm import cache
    a = cache.open_memmap_dir(os.path.join(cache_dir, "test"))
    return np.asarray(a["t"]).astype(np.int64), np.asarray(a["y0"])


def _blind(adapters, base_masks, cache_dir, X, M, ts, t, nbr, train_end, out_root, ds, data_dir, device) -> dict:
    """P7: score on P_blind (own lookback empty, a neighbour observed). Fallback, fixed before scoring:
    y0 of an empty-lookback sensor := the historical average; s_i := its mean observed training speed."""
    blind = rb.blind_windows(M, t, nbr)
    table = naive.historical_average(X, M, ts, train_end)
    y_ha = naive.predict_ha(table, ts, t)
    s_mean = rb.sensor_mean_speed(X, M, train_end)
    res = {"fallback": {"y0": "historical average (slot of week, training steps only)",
                        "s": "sensor's mean observed training speed"},
           "n_blind_sensor_windows": int(blind.sum()), "models": {}}
    if not blind.any():
        res["note"] = "P_blind is empty on this split"
        return res
    sums = {}
    for mname, model in adapters.items():
        tt, yhat = adapter_preds(model, base_masks[mname], cache_dir, X, M, device, fallback=(y_ha, s_mean))
        m = _save_score(os.path.join(out_root, mname, "blind"), tt, yhat, ds, data_dir, windows=blind)
        res["models"][mname], sums[mname] = _mae(m), os.path.join(out_root, mname, "blind", "day_sums.npz")
    m = score(os.path.join(out_root, "gwn", "base", "test_preds.npz"), ds, "test", data_dir, windows=blind, tag="blind_")
    res["models"]["gwn"], sums["gwn"] = _mae(m), os.path.join(out_root, "gwn", "base", "blind_day_sums.npz")
    m = _save_score(os.path.join(out_root, "hist-avg", "blind"), t, y_ha, ds, data_dir, windows=blind)
    res["models"]["hist-avg"], sums["hist-avg"] = _mae(m), os.path.join(out_root, "hist-avg", "blind", "day_sums.npz")
    res["n_targets"] = m["populations"]["all"]["n_targets"]
    loaded = {k: stats.load(v) for k, v in sums.items()}
    for a, b in (("gat", "hist-avg"), ("gwn", "hist-avg"), ("mlp", "hist-avg"), ("gat", "gwn"), ("gat", "mlp")):
        res[f"{a}_minus_{b}"] = {k: dict(zip(("diff", "lo", "hi"), stats.paired_diff(loaded[a], loaded[b], h=h)))
                                 for k, h in (("h12", 12), ("avg", "avg"))}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache-root", default="cache", dest="cache_root")
    ap.add_argument("--cache", default="bolt-L12", dest="cache_name")
    ap.add_argument("--results", default="results")
    ap.add_argument("--gat-ckpt", default=None, dest="gat_ckpt")
    ap.add_argument("--mlp-ckpt", default=None, dest="mlp_ckpt")
    ap.add_argument("--gwn-ckpt", default=None, dest="gwn_ckpt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--gwn-ref", default=None, dest="gwn_ref",
                    help="metrics.json the 0%% Graph WaveNet MAE must match (default: the committed J1 run)")
    s = run(**vars(ap.parse_args()))
    print(json.dumps({"checks": s["checks"], "blind": {k: v for k, v in s["blind"].items() if k != "models"}},
                     indent=2, default=float))
