import json
import os

import numpy as np

from scripts import rq3


def _run(root, run, mae, pops=("all",), meta=None):
    d = os.path.join(root, run)
    os.makedirs(d)
    cnt = np.full((len(pops), 24, 12), 100.0)
    np.savez(os.path.join(d, "day_sums.npz"), days=np.arange(24), populations=np.array(pops),
             abs=cnt * mae, sq=cnt * mae ** 2, cnt=cnt)
    if meta:
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))


def test_rq3_skips_missing_and_pairs_on_p_all(tmp_path):
    res, data = str(tmp_path / "results"), str(tmp_path / "data")
    os.makedirs(data)
    np.savez(os.path.join(data, "metr_la_windows.npz"), train_t=np.arange(1000), val_t=np.arange(100), test_t=np.arange(200))
    _run(os.path.join(res, "adapter-matrix-bolt-L12"), "gat-bolt-L12-f5-s651", 4.0, ("all", "onset"),
         {"wall_seconds": 100.0, "trained_params": 10, "frozen_params": 0})
    _run(res, "gwn-L12-f5-s651", 4.5, ("all",), {"wall_seconds": 1000.0, "trained_params": 99, "frozen_params": 0})
    s = rq3.run(res, str(tmp_path / "fig"), data)
    assert "patchtst-L12-f5-s651" in s["missing"] and s["n_curve_points"] == 2
    assert np.isclose(s["H4"]["diff"], -0.5) and s["H4"]["supported"]
    cost = {r["run"]: r for r in __import__("csv").DictReader(open(os.path.join(res, "rq3", "cost.csv")))}
    assert np.isclose(float(cost["gat-bolt-L12-f5-s651"]["cache_share_s"]), (50 + 300) / 69.1, atol=0.1)
