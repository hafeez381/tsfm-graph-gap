"""Guide C19 checks as tests: draws, masks, GWNMasked, the scorer's sensor and window options, P7."""
import json
import os

import numpy as np
import pytest
import torch

from tgg.adapter.model import Adapter, combine_mask, masks
from tgg.eval import robustness as rb
from tgg.eval import stats
from tgg.eval.harness import score

N = 12


def _nbr(seed=0):
    rng = np.random.default_rng(seed)
    u = np.triu(rng.random((N, N)) < 0.4, 1)
    return u | u.T | np.eye(N, dtype=bool)


def test_drop_sensors_count_and_draws_are_reproducible():
    d = rb.drop_sensors(N, 0.25, np.random.default_rng(1))
    assert d.sum() == 3
    a, b = rb.draws(N, _nbr()), rb.draws(N, _nbr())
    assert len(a) == len(rb.SETTINGS) * rb.N_DRAWS
    for x, y in zip(a, b):
        assert x["setting"] == y["setting"]
        assert np.array_equal(x.get("dropped", x.get("nbr")), y.get("dropped", y.get("nbr")))
    drops = [x["dropped"] for x in a if x["setting"] == "drop50"]
    assert not np.array_equal(drops[0], drops[1])                  # three different draws


def test_remove_edges_symmetric_pairs_and_keeps_diagonal():
    nbr = _nbr()
    E = int(np.triu(nbr, 1).sum())
    out, removed = rb.remove_edges(nbr, 0.5, np.random.default_rng(2))
    assert len(removed) == round(0.5 * E)
    assert (out == out.T).all() and out.diagonal().all()
    assert int(np.triu(out, 1).sum()) == E - len(removed)
    A = nbr.astype(np.float32) * 0.7
    A2 = rb.remove_pairs(A, removed)
    assert (A2[removed[:, 0], removed[:, 1]] == 0).all() and (A2[removed[:, 1], removed[:, 0]] == 0).all()


def _adapter_inputs(B=4, d=16):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(B, N, d, generator=g), torch.randn(B, N, 12, generator=g) + 60,
            torch.rand(B, N, generator=g) + 50, torch.ones(B, N, dtype=torch.bool))


def _adapter(d=16):
    torch.manual_seed(0)
    m = Adapter(d=d)
    torch.nn.init.normal_(m.Wg.weight, std=0.1)
    return m.eval()


def test_adapter_noise_in_dropped_sensors_leaves_others_bit_identical():
    model, (h, y0, s, obs) = _adapter(), _adapter_inputs()
    dropped = np.zeros(N, bool)
    dropped[[1, 4, 7]] = True
    mask = combine_mask(rb.adapter_mask(masks(torch.from_numpy(_nbr()))["gat"], dropped), obs)
    j = torch.from_numpy(dropped)
    h2, y02, s2 = h.clone(), y0.clone(), s.clone()
    for t in (h2, y02, s2):
        t[:, j] = 1e3 * torch.randn(t[:, j].shape)
    with torch.no_grad():
        a, _ = model(h, y0, s, mask)
        b, _ = model(h2, y02, s2, mask)
    assert torch.equal(a[:, ~j], b[:, ~j])
    assert not torch.equal(a[:, j], b[:, j])                       # a dropped sensor still reads itself


def test_mlp_unchanged_under_edge_removal():
    model, (h, y0, s, obs) = _adapter(), _adapter_inputs()
    nbr2, _ = rb.remove_edges(_nbr(), 0.5, np.random.default_rng(3))
    with torch.no_grad():
        a, _ = model(h, y0, s, combine_mask(masks(torch.from_numpy(_nbr()))["mlp"], obs))
        b, _ = model(h, y0, s, combine_mask(masks(torch.from_numpy(nbr2))["mlp"], obs))
    assert torch.equal(a, b)


def test_gwn_masked_identity_and_noise_bit_identical_in_float64():
    pytest.importorskip("tsl")
    from tgg.baselines import gwn
    torch.manual_seed(0)
    A = (_nbr() & ~np.eye(N, dtype=bool)).astype(np.float32)
    model, ei, ew = gwn.build(N, A)
    model.eval()
    x = torch.randn(3, 12, N, 2)
    with torch.no_grad():
        assert torch.equal(model(x, ei, ew), rb.GWNMasked(model, np.zeros(N, bool))(x, ei, ew))
    model = model.double()
    dropped = np.zeros(N, bool)
    dropped[[0, 5]] = True
    wrapped = rb.GWNMasked(model, dropped)
    x = x.double()
    xn = x.clone()
    xn[:, :, torch.from_numpy(dropped)] = 100 * torch.randn(3, 12, 2, 2, dtype=torch.float64)
    with torch.no_grad():
        a, b = wrapped(x, ei, ew.double()), wrapped(xn, ei, ew.double())
    keep = torch.from_numpy(~dropped)
    assert torch.equal(a[:, :, keep], b[:, :, keep])
    assert "get_learned_adj" not in model.__dict__       # the patch is removed after forward


def test_blind_windows():
    M = np.ones((40, 3), np.uint8)
    M[10:30, 0] = 0
    M[10:30, 2] = 0
    nbr = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], bool)
    t = np.arange(25, 30)
    b = rb.blind_windows(M, t, nbr)
    assert b[:, 0].all() and not b[:, 1].any() and not b[:, 2].any()   # sensor 2 has no observed neighbour


def _toy_data(tmp_path):
    rng = np.random.default_rng(0)
    T = 300
    X = (60 + rng.normal(0, 2, (T, N))).astype(np.float32)
    M = np.ones((T, N), np.uint8)
    ts = (1_330_000_000 + 300 * np.arange(T)).astype(np.int64)
    np.savez(tmp_path / "toy.npz", X=X, M=M, ts=ts)
    t = np.arange(20, 280)
    np.savez(tmp_path / "toy_windows.npz", test_t=t)
    return X, t


def test_score_sensors_and_windows_and_tag(tmp_path):
    X, t = _toy_data(tmp_path)
    yhat = np.full((len(t), N, 12), 60, np.float32)
    yhat[:, 0] += 100                                              # a huge error on sensor 0 only
    path = tmp_path / "p" / "test_preds.npz"
    os.makedirs(path.parent)
    np.savez(path, t=t, yhat=yhat)
    full = score(str(path), "toy", "test", str(tmp_path))
    kept = np.ones(N, bool)
    kept[0] = False
    part = score(str(path), "toy", "test", str(tmp_path), sensors=kept, tag="k_")
    assert part["populations"]["all"]["mae_avg"] < full["populations"]["all"]["mae_avg"] - 5
    assert part["populations"]["all"]["n_targets"] == full["populations"]["all"]["n_targets"] * (N - 1) // N
    assert (path.parent / "k_metrics.json").exists() and json.load(open(path.parent / "metrics.json")) == full
    w = np.zeros((len(t), N), bool)
    w[:, 0] = True
    only0 = score(str(path), "toy", "test", str(tmp_path), windows=w, tag="w_")
    assert only0["populations"]["all"]["mae_avg"] > 90


def test_rise_diff_identical_is_exactly_zero(tmp_path):
    X, t = _toy_data(tmp_path)
    dss = []
    for k in range(2):
        p = tmp_path / f"r{k}" / "test_preds.npz"
        os.makedirs(p.parent)
        np.savez(p, t=t, yhat=np.full((len(t), N, 12), 60 + k, np.float32))
        score(str(p), "toy", "test", str(tmp_path))
        dss.append(stats.load(str(p.parent / "day_sums.npz")))
    a1, a0 = dss
    assert stats.rise_diff([(a1, a0, a1, a0)] * 3) == (0.0, 0.0, 0.0)
    d, lo, hi = stats.rise_diff([(a1, a0, a0, a0)])
    assert lo <= d <= hi and d != 0


def test_smoke_run_passes_its_checks(tmp_path):
    pytest.importorskip("tsl")
    from scripts.robustness import run
    s = run("smoke", "metr_la", "data", str(tmp_path / "c"), "bolt-L12", str(tmp_path / "r"), None, None, None)
    c = s["checks"]
    assert c["gwn_wrapper_identity"] and c["noise_in_dropped_bit_identical"]["gat"]
    assert c["noise_in_dropped_bit_identical"]["gwn"] and c["mlp_unchanged_under_edge_removal"]["pass"]
    assert s["blind"]["n_blind_sensor_windows"] > 0
    assert os.path.exists(tmp_path / "r" / "robust" / "gat" / "drop10-0" / "test_preds.npz")
    assert set(s["settings"]) == {rb.setting_name(k, f) for k, f in rb.SETTINGS}
