import numpy as np
import torch

from tgg.baselines import gwn

N, T, L, H = 10, 400, 12, 12


def _graph():
    rng = np.random.default_rng(0)
    upper = np.triu(rng.random((N, N)) < 0.3, 1)
    return (upper | upper.T).astype(np.float32)


def test_scaler_fits_on_training_steps_only():
    X_filled = np.arange(T, dtype=np.float32)[:, None].repeat(N, 1)
    train_end = 100
    scaler = gwn.Scaler.fit(X_filled, train_end)
    assert abs(scaler.mean - X_filled[:train_end].mean()) < 1e-3
    assert abs(scaler.std - X_filled[:train_end].std()) < 1e-3
    x = np.array([scaler.mean], dtype=np.float32)
    assert round(float(scaler.transform(x)[0]), 6) == 0.0
    assert round(float(scaler.inverse(scaler.transform(x))[0]), 4) == round(scaler.mean, 4)


def test_build_has_about_300k_params_and_is_trainable():
    model, edge_index, edge_weight = gwn.build(N, _graph())
    n = sum(p.numel() for p in model.parameters())
    assert 250_000 < n < 350_000, n
    assert all(p.requires_grad for p in model.parameters())


def test_predict_output_shape_is_B_N_H():
    model, edge_index, edge_weight = gwn.build(N, _graph())
    scaler = gwn.Scaler(mean=60.0, std=5.0)
    x = torch.randn(4, L, N, 2)
    yhat = gwn.predict(model, edge_index, edge_weight, x, scaler)
    assert yhat.shape == (4, N, H)


def test_predict_is_denormalised_to_mph_scale():
    """A model whose readout is forced to 0 must predict exactly the scaler's mean."""
    model, edge_index, edge_weight = gwn.build(N, _graph())
    for p in model.parameters():
        p.detach().zero_()
    scaler = gwn.Scaler(mean=61.5, std=5.2)
    x = torch.randn(2, L, N, 2)
    yhat = gwn.predict(model, edge_index, edge_weight, x, scaler)
    assert torch.allclose(yhat, torch.full_like(yhat, 61.5), atol=1e-4)


def test_make_input_is_zscored_and_time_ordered():
    rng = np.random.default_rng(1)
    X_filled = rng.normal(60, 5, (T, N)).astype(np.float32)
    tod = (np.arange(T) % 288 / 288.0).astype(np.float32)
    scaler = gwn.Scaler.fit(X_filled, 200)
    t = np.array([250, 300])
    x = gwn.make_input(X_filled, tod, t, scaler)
    assert x.shape == (2, L, N, 2)
    # last lookback step (index -1) is t itself
    expected = scaler.transform(X_filled[t])
    assert np.allclose(x[:, -1, :, 0], expected, atol=1e-5)
    assert np.allclose(x[:, -1, :, 1], tod[t][:, None], atol=1e-5)


def test_lookback_ids_are_oldest_first():
    t = np.array([50])
    lb = gwn.lookback_ids(t, Lw=L)
    assert lb.shape == (1, L)
    assert lb[0, -1] == 50
    assert lb[0, 0] == 50 - (L - 1)
    assert np.array_equal(lb[0], np.arange(50 - L + 1, 51))


def test_time_budget_stops_and_resume_continues(tmp_path):
    from scripts.train_gwn import run
    a = run(1.0, "smoke", "metr_la", "data", str(tmp_path), device="cpu", max_hours=0.0)
    assert a["meta"]["stopped_by_time"] and a["meta"]["epochs_run"] == 1
    b = run(1.0, "smoke", "metr_la", "data", str(tmp_path), device="cpu", resume=True)
    assert not b["meta"]["stopped_by_time"] and b["meta"]["epochs_run"] == 3


def test_make_input_no_tod_and_default_pinned():
    rng = np.random.default_rng(7)
    X_filled = rng.normal(60, 5, (T, N)).astype(np.float32)
    tod = (np.arange(T) % 288 / 288.0).astype(np.float32)
    scaler = gwn.Scaler.fit(X_filled, 200)
    t = np.array([250, 300, 350])

    x_def = gwn.make_input(X_filled, tod, t, scaler)
    x_false = gwn.make_input(X_filled, tod, t, scaler, no_tod=False)
    assert x_def.shape == (3, L, N, 2)
    assert np.array_equal(x_def, x_false)

    x_notod = gwn.make_input(X_filled, tod, t, scaler, no_tod=True)
    x_notod_none = gwn.make_input(X_filled, None, t, scaler, no_tod=True)
    assert x_notod.shape == (3, L, N, 1)
    assert np.array_equal(x_notod[..., 0], x_def[..., 0])
    assert np.array_equal(x_notod, x_notod_none)


def test_build_and_predict_no_tod_and_default_bit_identical():
    from tgg.seed import seed_everything
    A = _graph()
    scaler = gwn.Scaler(mean=60.0, std=5.0)
    x2 = torch.randn(3, L, N, 2)

    seed_everything(651)
    m_def, ei_def, ew_def = gwn.build(N, A)
    seed_everything(651)
    m_false, ei_false, ew_false = gwn.build(N, A, {"no_tod": False})
    for (k1, v1), (k2, v2) in zip(m_def.state_dict().items(), m_false.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    m_def.eval()
    m_false.eval()
    with torch.no_grad():
        assert torch.equal(gwn.predict(m_def, ei_def, ew_def, x2, scaler),
                           gwn.predict(m_false, ei_false, ew_false, x2, scaler))

    m_notod, ei_nt, ew_nt = gwn.build(N, A, {"no_tod": True})
    n_def = sum(p.numel() for p in m_def.parameters())
    n_notod = sum(p.numel() for p in m_notod.parameters())
    assert n_def - n_notod == gwn.DEFAULTS["hidden_size"]
    x1 = torch.randn(3, L, N, 1)
    yhat = gwn.predict(m_notod, ei_nt, ew_nt, x1, scaler)
    assert yhat.shape == (3, N, H)


def test_train_gwn_no_tod_smoke_and_default_bit_identical(tmp_path):
    from scripts.train_gwn import run
    d1, d2, d3 = tmp_path / "def", tmp_path / "explicit_false", tmp_path / "notod"
    r_def = run(1.0, "smoke", "metr_la", "data", str(d1), device="cpu")
    r_false = run(1.0, "smoke", "metr_la", "data", str(d2), device="cpu", no_tod=False)
    assert r_def["run_id"] == "gwn-L12-f100-s651"
    assert r_def["meta"]["no_tod"] is False
    assert r_def["test_metrics"] == r_false["test_metrics"]
    assert np.array_equal(
        np.load(d1 / "gwn-L12-f100-s651" / "test_preds.npz")["yhat"],
        np.load(d2 / "gwn-L12-f100-s651" / "test_preds.npz")["yhat"],
    )

    r_nt = run(1.0, "smoke", "metr_la", "data", str(d3), device="cpu", no_tod=True)
    assert r_nt["run_id"] == "gwn-notod-L12-f100-s651"
    assert r_nt["meta"]["no_tod"] is True
    assert r_nt["meta"]["trained_params"] == r_def["meta"]["trained_params"] - gwn.DEFAULTS["hidden_size"]
    assert (d3 / "gwn-notod-L12-f100-s651" / "best.pt").is_file()
    assert (d3 / "gwn-notod-L12-f100-s651" / "day_sums.npz").is_file()
