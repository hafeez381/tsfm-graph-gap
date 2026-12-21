"""Guide C24: the extra adapter variants (P1 calendar input, P8 k-hop masks, P5 learned top-k mask)."""
import numpy as np
import torch

from tgg.adapter.data import N_CAL, calendar_features
from tgg.adapter.model import Adapter, combine_mask, masks
from tgg.adapter.train import train
from tgg.baselines.naive import historical_average
from tgg.eval.metrics import masked_mae
from tests.test_adapter_train import D, H, _data, _fake_cache, _nbr

N = 10


# ---- P1: time of day and the historical-average forecast as an extra input ----

def _ts(T):
    return (1_330_000_000 + 300 * np.arange(T)).astype(np.int64)


def test_default_adapter_is_unchanged_by_the_extra_input_option():
    torch.manual_seed(0)
    plain = Adapter(d=D)
    torch.manual_seed(0)
    cal = Adapter(d=D, n_extra=N_CAL)
    assert sum(p.numel() for p in Adapter().parameters()) == 37836        # Decision 7, job J12's adapter
    assert sum(p.numel() for p in Adapter(n_extra=N_CAL).parameters()) == 37836 + N_CAL * 64
    for k, v in plain.state_dict().items():                                # same init values: J12 reproduces
        assert torch.equal(v, cal.state_dict()[k]), k


def test_calendar_yhat_equals_y0_at_init_and_c_is_required():
    g = torch.Generator().manual_seed(0)
    h, y0, s = torch.randn(2, N, D, generator=g), torch.randn(2, N, H, generator=g), torch.rand(2, N, generator=g) + .5
    m = combine_mask(masks(_nbr())["gat"], torch.ones(2, N, dtype=torch.bool))
    a = Adapter(d=D, n_extra=N_CAL)
    yhat, _ = a(h, y0, s, m, torch.randn(2, N, N_CAL, generator=g))
    assert torch.equal(yhat, y0)
    for model, c in ((a, None), (Adapter(d=D), torch.zeros(2, N, N_CAL))):
        try:
            model(h, y0, s, m, c)
            raise AssertionError("mismatched c accepted")
        except ValueError:
            pass


def test_calendar_features_use_training_steps_only():
    X, M = _data()
    T, train_end, t = len(X), 280, 300                                    # window t lies after train_end
    ts = _ts(T)
    y0, s = np.repeat(X[t][:, None], H, 1), np.full(N, 60.0, np.float32)
    c = calendar_features(ts, t, historical_average(X, M, ts, train_end), y0, s)
    assert c.shape == (N, N_CAL)
    np.testing.assert_allclose(c[:, :H] ** 2 + c[:, H:2 * H] ** 2, 1, atol=1e-6)
    assert (c[:, :2 * H] == c[:1, :2 * H]).all()                          # time of day is the same for every sensor
    X2 = X.copy()
    X2[train_end:] += 100.0                                               # change every non-training step, targets included
    c2 = calendar_features(ts, t, historical_average(X2, M, ts, train_end), y0, s)
    assert np.array_equal(c, c2)


def test_calendar_training_starts_at_zero_shot(tmp_path):
    X, M = _data()
    train_t, val_t = np.arange(20, 60, dtype=np.int64), np.arange(100, 140, dtype=np.int64)
    cache_dir = _fake_cache(tmp_path, X, M, {"train": train_t, "val": val_t})
    ts = _ts(len(X))
    out = train({"cache_dir": cache_dir, "variant": "mlp", "X": X, "M": M, "train_ids": train_t, "nbr": _nbr(),
                 "d": D, "eval_every": 1000, "max_steps": 1, "cal": (ts, historical_average(X, M, ts, 80))})
    future = val_t[:, None] + np.arange(1, H + 1)
    zs = masked_mae(X[future].transpose(0, 2, 1), np.repeat(X[val_t][:, :, None], H, 2),
                    M[future].transpose(0, 2, 1).astype(bool))
    assert abs(out["history"][0]["val_mae"] - zs) < 1e-4
    assert "Wc.weight" in out["best_state"]


# ---- P8: 2- and 3-hop neighbourhoods of the symmetric road graph ----

def _path_graph(n=N):
    """A path 0-1-2-...: k hops reach exactly |i - j| <= k."""
    i = torch.arange(n)
    return (i[:, None] - i[None, :]).abs() <= 1


def test_hop_masks_grow_and_match_graph_distance():
    from tgg.adapter.model import hop_mask
    nbr = _path_graph()
    i = torch.arange(N)
    mk = masks(nbr)
    assert torch.equal(hop_mask(nbr, 1), nbr)                             # the 1-hop point is job J12's GAT
    for k, name in ((2, "gat-hop2"), (3, "gat-hop3")):
        assert torch.equal(mk[name], (i[:, None] - i[None, :]).abs() <= k)
    r = _nbr()                                                            # any graph: 1 ⊆ 2 ⊆ 3, strictly where it can grow
    g = torch.zeros(N, N, dtype=torch.bool)
    g[0, 1] = g[1, 0] = g[1, 2] = g[2, 1] = True
    g |= torch.eye(N, dtype=torch.bool)
    for graph in (r, g, _path_graph()):
        m1, m2, m3 = graph, masks(graph)["gat-hop2"], masks(graph)["gat-hop3"]
        assert (m1 <= m2).all() and (m2 <= m3).all() and torch.equal(m2, m2.T)
    assert masks(g)["gat-hop2"][0, 2] and not g[0, 2]


def test_hop_variant_only_reads_its_neighbourhood():
    nbr = _path_graph()
    g = torch.Generator().manual_seed(2)
    h, y0, s = torch.randn(1, N, D, generator=g), torch.randn(1, N, H, generator=g), torch.ones(1, N)
    m = combine_mask(masks(nbr)["gat-hop2"], torch.ones(1, N, dtype=torch.bool))
    a = Adapter(d=D)
    torch.nn.init.normal_(a.Wg.weight)
    y, _ = a(h, y0, s, m)
    h2 = h.clone()
    h2[0, 5] += 1.0                                                       # sensor 5 is 3 hops from sensor 2
    y2, _ = a(h2, y0, s, m)
    assert torch.equal(y[0, 2], y2[0, 2]) and not torch.equal(y[0, 3], y2[0, 3])


# ---- P5: learned top-10 adjacency ----

def test_learned_mask_has_exactly_k_plus_self_per_row_and_attention_stays_inside():
    n, B = 30, 2
    a = Adapter(d=D, n_nodes=n)
    lm = a.learned_mask()
    assert lm.shape == (n, n) and (lm.sum(1) == 11).all() and lm.diagonal().all()
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in Adapter(d=D).parameters()) + 2 * n * 10
    g = torch.Generator().manual_seed(3)
    h, y0, s = torch.randn(B, n, D, generator=g), torch.randn(B, n, H, generator=g), torch.ones(B, n)
    full = combine_mask(masks(torch.eye(n, dtype=torch.bool))["gat-learned"], torch.ones(B, n, dtype=torch.bool))
    yhat, alpha = a(h, y0, s, full)
    assert torch.equal(yhat, y0)                                          # A3 still holds
    assert (alpha[:, :, ~lm] == 0).all()
    torch.testing.assert_close(alpha.sum(-1), torch.ones_like(alpha.sum(-1)))


def test_learned_adjacency_gets_gradients():
    n = 30
    a = Adapter(d=D, n_nodes=n)
    torch.nn.init.normal_(a.Wg.weight)
    g = torch.Generator().manual_seed(4)
    h, y0 = torch.randn(2, n, D, generator=g), torch.randn(2, n, H, generator=g)
    full = combine_mask(torch.ones(n, n, dtype=torch.bool), torch.ones(2, n, dtype=torch.bool))
    a(h, y0, torch.ones(2, n), full)[0].abs().sum().backward()
    assert a.E1.grad.abs().sum() > 0 and a.E2.grad.abs().sum() > 0


# ---- Ablation 1: two GAT layers ----

def test_two_layer_adapter_has_42060_params_and_starts_at_zero_shot():
    assert sum(p.numel() for p in Adapter(layers=2).parameters()) == 42060      # 37,836 + m^2 + 2m
    nbr = _path_graph()
    g = torch.Generator().manual_seed(5)
    h, y0, s = torch.randn(1, N, D, generator=g), torch.randn(1, N, H, generator=g), torch.ones(1, N)
    m = combine_mask(masks(nbr)["gat"], torch.ones(1, N, dtype=torch.bool))
    a = Adapter(d=D, layers=2)
    assert torch.equal(a(h, y0, s, m)[0], y0)
    torch.nn.init.normal_(a.Wg.weight)
    y = a(h, y0, s, m)[0]
    h2 = h.clone()
    h2[0, 4] += 1.0                                                       # 2 hops from sensor 2: now read, 3 hops is not
    y2 = a(h2, y0, s, m)[0]
    assert not torch.equal(y[0, 2], y2[0, 2]) and torch.equal(y[0, 1], y2[0, 1])


# ---- GATv2 (§0.9 row P3 fired) ----

def test_gatv2_params_mask_and_zero_shot_start():
    assert sum(p.numel() for p in Adapter(gatv2=True).parameters()) == 37836 - 4 * 16   # one a per head, not two
    nbr = _path_graph()
    g = torch.Generator().manual_seed(6)
    h, y0, s = torch.randn(2, N, D, generator=g), torch.randn(2, N, H, generator=g), torch.ones(2, N)
    m = combine_mask(masks(nbr)["gatv2"], torch.ones(2, N, dtype=torch.bool))
    a = Adapter(d=D, gatv2=True)
    yhat, alpha = a(h, y0, s, m)
    assert torch.equal(yhat, y0) and alpha.shape == (2, 4, N, N)
    assert (alpha[:, :, ~nbr] == 0).all()
    torch.testing.assert_close(alpha.sum(-1), torch.ones(2, 4, N))
    torch.nn.init.normal_(a.Wg.weight)
    h2 = h.clone()
    h2[0, 5] += 1.0                                                       # 2 hops from sensor 3: not read
    assert torch.equal(a(h, y0, s, m)[0][0, 3], a(h2, y0, s, m)[0][0, 3])


def test_gatv2_training_starts_at_zero_shot(tmp_path):
    X, M = _data()
    train_t, val_t = np.arange(20, 60, dtype=np.int64), np.arange(100, 140, dtype=np.int64)
    cache_dir = _fake_cache(tmp_path, X, M, {"train": train_t, "val": val_t})
    out = train({"cache_dir": cache_dir, "variant": "gatv2", "X": X, "M": M, "train_ids": train_t, "nbr": _nbr(),
                 "d": D, "eval_every": 1000, "max_steps": 1})
    future = val_t[:, None] + np.arange(1, H + 1)
    zs = masked_mae(X[future].transpose(0, 2, 1), np.repeat(X[val_t][:, :, None], H, 2),
                    M[future].transpose(0, 2, 1).astype(bool))
    assert abs(out["history"][0]["val_mae"] - zs) < 1e-4 and "gat.a" in out["best_state"]


# ---- kernels run on without the Hugging Face secret ----

def test_no_hf_secret_returns_none_and_kernels_do_not_exit_on_it(capsys):
    import glob
    from tgg.ckpt import kaggle_hf_repo
    assert kaggle_hf_repo() is None                                       # no kaggle_secrets off Kaggle
    assert "WARNING" in capsys.readouterr().out
    kernels = glob.glob("kaggle/kernels/adapter-extra-*/run.py")
    assert len(kernels) == 5
    for k in kernels:
        src = open(k).read()
        assert "HF_REPO = kaggle_hf_repo()" in src and "HF_ARGS" in src and "HF_TOKEN" not in src.split('"""')[2], k


# ---- Final extras: P15 (--cal-parts), P11 (fraction-scoped HA), P16 (gat-learned + cal), P18 (pems_bay + cal) ----

def test_p15_cal_parts_features_params_and_default_pin(tmp_path):
    from tgg.adapter.data import cal_dim
    from scripts.train_adapter import run as run_adapter

    assert cal_dim("all") == 3 * H == N_CAL
    assert cal_dim("tod") == 2 * H == 24
    assert cal_dim("ha") == H == 12

    X, M = _data()
    ts = _ts(len(X))
    ha = historical_average(X, M, ts, 280)
    t = 300
    y0, s = np.repeat(X[t][:, None], H, 1), np.full(N, 60.0, np.float32)

    c_def = calendar_features(ts, t, ha, y0, s)
    c_all = calendar_features(ts, t, ha, y0, s, parts="all")
    c_tod = calendar_features(ts, t, None, y0, s, parts="tod")
    c_ha = calendar_features(ts, t, ha, y0, s, parts="ha")
    assert np.array_equal(c_def, c_all)
    assert c_tod.shape == (N, 24) and c_ha.shape == (N, 12)
    assert np.array_equal(c_all, np.concatenate([c_tod, c_ha], axis=1))
    np.testing.assert_allclose(c_tod[:, :H] ** 2 + c_tod[:, H:] ** 2, 1.0, atol=1e-6)

    assert sum(p.numel() for p in Adapter(n_extra=cal_dim("tod")).parameters()) == 37836 + 24 * 64
    assert sum(p.numel() for p in Adapter(n_extra=cal_dim("ha")).parameters()) == 37836 + 12 * 64
    assert sum(p.numel() for p in Adapter(n_extra=cal_dim("all")).parameters()) == 37836 + 36 * 64

    # Default pinning: cal_parts="all" is bit-identical to default, and calendar=False is unchanged
    cache_root, res_dir = str(tmp_path / "cache"), str(tmp_path / "res")
    r_all_def = run_adapter("bolt-L12", "mlp", 1.0, "smoke", "metr_la", "data", cache_root, res_dir,
                            device="cpu", seed=651, calendar=True)
    r_all_exp = run_adapter("bolt-L12", "mlp", 1.0, "smoke", "metr_la", "data", cache_root, res_dir + "_b",
                            device="cpu", seed=651, calendar=True, cal_parts="all")
    r_tod = run_adapter("bolt-L12", "mlp", 1.0, "smoke", "metr_la", "data", cache_root, res_dir,
                        device="cpu", seed=651, calendar=True, cal_parts="tod")
    r_ha = run_adapter("bolt-L12", "mlp", 1.0, "smoke", "metr_la", "data", cache_root, res_dir,
                       device="cpu", seed=651, calendar=True, cal_parts="ha")

    assert r_all_def["run_id"] == "mlp-cal-bolt-L12-f100-s651"
    assert r_all_exp["run_id"] == "mlp-cal-bolt-L12-f100-s651"
    assert r_tod["run_id"] == "mlp-caltod-bolt-L12-f100-s651"
    assert r_ha["run_id"] == "mlp-calha-bolt-L12-f100-s651"
    assert r_tod["meta"]["trained_params"] == 37836 + 24 * 64
    assert r_ha["meta"]["trained_params"] == 37836 + 12 * 64

    st1 = torch.load(f"{res_dir}/{r_all_def['run_id']}/best.pt", weights_only=True)
    st2 = torch.load(f"{res_dir}_b/{r_all_exp['run_id']}/best.pt", weights_only=True)
    assert all(torch.equal(st1[k], st2[k]) for k in st1)

    # Without --calendar, plain run is unchanged and passing cal_parts != 'all' raises ValueError
    r_plain = run_adapter("bolt-L12", "mlp", 1.0, "smoke", "metr_la", "data", cache_root, res_dir,
                          device="cpu", seed=651, calendar=False)
    assert r_plain["run_id"] == "mlp-bolt-L12-f100-s651" and r_plain["meta"]["trained_params"] == 37836
    try:
        run_adapter("bolt-L12", "mlp", 1.0, "smoke", "metr_la", "data", cache_root, res_dir,
                    device="cpu", seed=651, calendar=False, cal_parts="tod")
        raise AssertionError("expected ValueError for cal_parts without calendar")
    except ValueError:
        pass


def test_p11_fraction_scoped_ha_excludes_earlier_steps_and_f100_unchanged(tmp_path):
    from tgg.data import windows
    from scripts.train_adapter import ha_fit_bounds

    T = 1000
    rng = np.random.default_rng(7)
    steps = np.arange(T)
    X = (60 + 8 * np.sin(2 * np.pi * steps / 288)[:, None] + rng.normal(0, 2, (T, N))).astype(np.float32)
    M = np.ones((T, N), dtype=np.uint8)
    ts = _ts(T)
    w = windows.make(T, L_long=288, H=H)
    train_end = int(w["train_end"])

    # Fraction 1.0: bounds equal (0, train_end), table identical to default historical_average
    ids_100 = windows.fraction_block(w["train_t"], 1.0)
    assert ha_fit_bounds(ids_100, train_end, 1.0, lookback=12, H=H) == (0, train_end)
    assert np.array_equal(historical_average(X, M, ts, train_end, train_start=0),
                          historical_average(X, M, ts, train_end))

    # Fraction 0.05: only steps read by the 5% block (lookback and targets) enter the HA table
    ids_5 = windows.fraction_block(w["train_t"], 0.05)
    start_5, end_5 = ha_fit_bounds(ids_5, train_end, 0.05, lookback=12, H=H)
    assert start_5 == int(ids_5[0]) - 11 and start_5 > 0
    assert end_5 == int(ids_5[-1]) + H + 1 and end_5 <= train_end

    X_corrupt = X.copy()
    X_corrupt[:start_5] += 100.0                                          # corrupt everything before block's first step
    ha_clean = historical_average(X, M, ts, end_5, train_start=start_5)
    ha_corrupt = historical_average(X_corrupt, M, ts, end_5, train_start=start_5)
    assert np.array_equal(ha_clean, ha_corrupt)

    # Full-range HA WOULD change under the same corruption (proving the scoping matters)
    assert not np.array_equal(historical_average(X, M, ts, train_end),
                              historical_average(X_corrupt, M, ts, train_end))

    # End-to-end check via scripts.train_adapter.run(..., fraction=0.05, calendar=True)
    # on a custom data_dir with clean vs pre-block-corrupted X
    import scripts.train_adapter as ta
    old_defaults = dict(ta.DEFAULTS)
    try:
        ta.DEFAULTS["eval_every"] = 10
        ta.DEFAULTS["max_steps"] = 20
        ta.DEFAULTS["patience_evals"] = 3
        ta.DEFAULTS["batch_windows"] = 8
        nbr_np = _nbr().numpy()
        cache_dir = str(tmp_path / "c_p11" / "bolt-L12")
        ta.make_fake_cache(cache_dir, X, M, w, d=512)
        d_clean, d_corrupt = str(tmp_path / "d_clean"), str(tmp_path / "d_corrupt")
        import os
        os.makedirs(d_clean); os.makedirs(d_corrupt)
        for ddir, xarr in ((d_clean, X), (d_corrupt, X_corrupt)):
            np.savez(f"{ddir}/metr_la.npz", X=xarr, M=M, X_filled=xarr, tod=np.zeros(T, np.float32), ts=ts)
            np.savez(f"{ddir}/metr_la_windows.npz", **w)
            np.savez(f"{ddir}/metr_la_graph.npz", A=nbr_np.astype(np.float32), nbr=nbr_np)
        r1 = ta.run("bolt-L12", "mlp", 0.05, "full", "metr_la", d_clean, str(tmp_path / "c_p11"),
                    str(tmp_path / "r1"), device="cpu", seed=651, calendar=True)
        r2 = ta.run("bolt-L12", "mlp", 0.05, "full", "metr_la", d_corrupt, str(tmp_path / "c_p11"),
                    str(tmp_path / "r2"), device="cpu", seed=651, calendar=True)
        assert r1["run_id"] == "mlp-cal-bolt-L12-f5-s651"
        assert r1["meta"]["ha_fit_start"] == start_5 and r1["meta"]["ha_fit_end"] == end_5
        assert r1["meta"]["best_val_mae"] == r2["meta"]["best_val_mae"]
        st1 = torch.load(f"{tmp_path}/r1/{r1['run_id']}/best.pt", weights_only=True)
        st2 = torch.load(f"{tmp_path}/r2/{r2['run_id']}/best.pt", weights_only=True)
        assert all(torch.equal(st1[k], st2[k]) for k in st1)
    finally:
        ta.DEFAULTS.update(old_defaults)


def test_p16_gat_learned_with_calendar(tmp_path):
    from scripts.train_adapter import run as run_adapter

    n, B = 30, 2
    a = Adapter(d=D, n_extra=N_CAL, n_nodes=n)
    expected = sum(p.numel() for p in Adapter(d=D).parameters()) + N_CAL * 64 + 2 * n * 10
    assert sum(p.numel() for p in a.parameters()) == expected
    g = torch.Generator().manual_seed(11)
    h = torch.randn(B, n, D, generator=g)
    y0 = torch.randn(B, n, H, generator=g)
    c = torch.randn(B, n, N_CAL, generator=g)
    full = combine_mask(masks(torch.eye(n, dtype=torch.bool))["gat-learned"], torch.ones(B, n, dtype=torch.bool))
    yhat, alpha = a(h, y0, torch.ones(B, n), full, c)
    assert torch.equal(yhat, y0)
    assert (alpha[:, :, ~a.learned_mask()] == 0).all()

    torch.nn.init.normal_(a.Wg.weight)
    a(h, y0, torch.ones(B, n), full, c)[0].abs().sum().backward()
    assert a.E1.grad.abs().sum() > 0 and a.E2.grad.abs().sum() > 0 and a.Wc.weight.grad.abs().sum() > 0

    res = run_adapter("bolt-L12", "gat-learned", 1.0, "smoke", "metr_la", "data",
                      str(tmp_path / "cache"), str(tmp_path / "res"), device="cpu", seed=651, calendar=True)
    assert res["run_id"] == "gat-learned-cal-bolt-L12-f100-s651"
    assert res["meta"]["calendar"] is True and res["meta"]["cal_parts"] == "all"
    assert res["meta"]["trained_params"] == 37836 + 36 * 64 + 2 * 10 * 10
    la = np.load(tmp_path / "res" / res["run_id"] / "learned_adj.npz")
    assert "mask" in la and "log_A" in la


def test_p18_pems_bay_calendar_timestamps_and_run(tmp_path):
    from scripts.train_adapter import run as run_adapter

    # PeMS-Bay 2017-01-01 00:00:00 UTC unix timestamps, 5-min grid
    pems_ts = (1_483_228_800 + 300 * np.arange(400)).astype(np.int64)
    X, M = _data()
    ha = historical_average(X, M, pems_ts, 280)
    y0, s = np.repeat(X[300][:, None], H, 1), np.full(N, 65.0, np.float32)
    c = calendar_features(pems_ts, 300, ha, y0, s)
    assert c.shape == (N, N_CAL) and np.isfinite(c).all()
    np.testing.assert_allclose(c[:, :H] ** 2 + c[:, H:2 * H] ** 2, 1.0, atol=1e-6)

    res = run_adapter("bolt-L12-pems", "mlp", 1.0, "smoke", "pems_bay", "data",
                      str(tmp_path / "cache"), str(tmp_path / "res"), device="cpu", seed=651, calendar=True)
    assert res["run_id"] == "mlp-cal-bolt-L12-pems-f100-s651"
    assert res["meta"]["calendar"] is True and res["meta"]["trained_params"] == 40140
