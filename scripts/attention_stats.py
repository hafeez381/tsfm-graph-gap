"""Attention row statistics of a trained adapter on every test window (guide C20, rows P3 and P9).

alpha_test500.npz holds only the first 500 test windows (two days), too few for a day bootstrap. This
recomputes the attention from the cache and best.pt on all test windows and keeps, per window and
sensor, the head-averaged statistics of tgg.eval.failure.attention_row_stats (a full alpha would be 2 GB).
Writes <results>/<run>/attn_stats.npz; scripts.failure_analysis reads it in place of alpha_test500.npz.

Usage: python -m scripts.attention_stats --mode smoke
       python -m scripts.attention_stats --mode full --ckpt <dir with <run>/best.pt> --run gat-bolt-L12-f100-s651
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from tgg.adapter.data import CacheDataset
from tgg.adapter.model import Adapter, combine_mask, masks
from tgg.adapter.train import DEFAULTS, _collate
from tgg.data import windows
from tgg.eval import failure as fa
from tgg.gitsha import git_sha


def run(mode: str, run_id: str, ckpt: str, data: str, cache_root: str, results: str, ds: str = "metr_la",
        device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "smoke":
        from scripts.train_adapter import SMOKE_T, _synthetic_data_and_graph, make_fake_cache
        d, nbr = _synthetic_data_and_graph()
        X, M = d["X"], d["M"]
        A = np.triu(nbr, 1).astype(np.float32)                         # a directed graph: j -> i for j < i
        cache_dir = os.path.join(cache_root, "_smoke_attn")
        if not os.path.exists(cache_dir):
            make_fake_cache(cache_dir, X, M, windows.make(SMOKE_T, L_long=288, H=12))
        torch.manual_seed(0)
        model = Adapter(d=DEFAULTS["d"], m=DEFAULTS["m"], heads=DEFAULTS["heads"], H=DEFAULTS["H"])
    else:
        dd, g = np.load(os.path.join(data, f"{ds}.npz")), np.load(os.path.join(data, f"{ds}_graph.npz"))
        X, M, nbr, A = dd["X"], dd["M"], g["nbr"], g["A"]
        cache_dir = os.path.join(cache_root, run_id.split("-")[1] + "-" + run_id.split("-")[2])   # bolt-L12
        model = Adapter(d=DEFAULTS["d"], m=DEFAULTS["m"], heads=DEFAULTS["heads"], H=DEFAULTS["H"])
        model.load_state_dict(torch.load(os.path.join(ckpt, run_id, "best.pt"), map_location="cpu"))
    model.to(device).eval()
    variant = run_id.split("-")[0]
    vmask = masks(torch.from_numpy(np.asarray(nbr)).to(device))[variant]
    up, down = fa.directions(A)

    loader = DataLoader(CacheDataset(cache_dir, "test", X, M, None), batch_size=128, shuffle=False,
                        collate_fn=_collate)
    parts, ts, first = [], [], None
    with torch.no_grad():
        for b in loader:
            obs = b["obs"].to(device)
            mask = combine_mask(vmask, obs)
            _, alpha = model(b["h"].to(device), b["y0"].to(device), b["s"].to(device), mask)
            alpha = alpha.float().cpu().numpy()
            if first is None:
                first = alpha
            parts.append(fa.attention_row_stats(alpha, mask.cpu().numpy(), up, down))
            ts.append(b["t"].numpy())
    out = {"t": np.concatenate(ts), **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]}}

    check = None                                                       # agreement with the saved 500 windows
    saved = os.path.join(ckpt or "", run_id, "alpha_test500.npz")
    if mode == "full" and os.path.exists(saved):
        z = np.load(saved)
        k = min(len(first), len(z["t"]))
        assert np.array_equal(z["t"][:k], out["t"][:k])
        check = float(np.abs(z["alpha"][:k].astype(np.float32) - first[:k]).max())

    run_dir = os.path.join(results, run_id if mode == "full" else "_smoke_attn")
    os.makedirs(run_dir, exist_ok=True)
    np.savez(os.path.join(run_dir, "attn_stats.npz"), **out)
    meta = {"git_sha": git_sha(), "run_id": run_id, "n_windows": int(len(out["t"])),
            "alpha_max_abs_diff_vs_alpha_test500_first_batch": check}
    with open(os.path.join(run_dir, "attn_stats_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    assert np.isfinite(out["self"]).all() and len(out["t"]) == len(np.unique(out["t"]))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--run", default="gat-bolt-L12-f100-s651", dest="run_id")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache-root", default="cache", dest="cache_root")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--device", default=None)
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
