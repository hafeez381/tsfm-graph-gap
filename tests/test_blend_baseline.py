"""Unit tests for the P12 per-horizon blend baseline (src/tgg/baselines/blend.py & scripts/blend_baseline.py)."""
import json
import os

import numpy as np
import pytest

from tgg.baselines import blend, naive
from tgg.eval import harness


def test_fit_horizon_weights_recovers_known_mix_and_respects_omega():
    rng = np.random.default_rng(0)
    n, N, H = 40, 6, 4
    y0 = rng.normal(50.0, 5.0, (n, N, H))
    ha = rng.normal(50.0, 5.0, (n, N, H))
    true_w = np.array([1.0, 0.73, 0.25, 0.0])
    y = true_w[None, None, :] * y0 + (1.0 - true_w[None, None, :]) * ha
    omega = np.ones((n, N, H), dtype=bool)
    # Poison unmasked targets so a bug ignoring omega would fail loudly.
    omega[:5, :2, :] = False
    y[~omega] = 1e6

    w, mae_b, mae_y0, mae_ha = blend.fit_horizon_weights(y0, ha, y, omega)
    np.testing.assert_allclose(w, true_w, atol=1e-9)
    np.testing.assert_allclose(mae_b, 0.0, atol=1e-9)
    assert mae_b[1] < mae_y0[1] and mae_b[1] < mae_ha[1]


def test_predict_blend_matches_convex_combination():
    y0 = np.full((3, 2, 2), 60.0, dtype=np.float32)
    ha = np.full((3, 2, 2), 40.0, dtype=np.float32)
    out = blend.predict_blend(y0, ha, np.array([0.75, 0.25]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[:, :, 0], 55.0)
    np.testing.assert_allclose(out[:, :, 1], 45.0)


def test_fit_horizon_weights_rejects_bad_inputs():
    a = np.zeros((2, 2, 2))
    with pytest.raises(ValueError):
        blend.fit_horizon_weights(a, a, a, np.zeros((2, 2, 2), dtype=bool))
    with pytest.raises(ValueError):
        blend.fit_horizon_weights(a, a, a, np.ones((2, 2, 2), dtype=bool), grid=np.array([-0.1, 0.5]))


def test_blend_script_end_to_end_uses_harness_score(tmp_path):
    from scripts import blend_baseline

    rng = np.random.default_rng(651)
    T, N, H = 900, 5, 12
    ts = (1_330_000_000 + 300 * np.arange(T)).astype(np.int64)
    X = (55.0 + 10.0 * np.sin(2 * np.pi * np.arange(T) / 288)[:, None] + rng.normal(0, 1.0, (T, N))).astype(np.float32)
    M = np.ones((T, N), dtype=np.uint8)
    train_end = 500
    val_t = np.arange(520, 620, dtype=np.int64)
    test_t = np.arange(650, 880, dtype=np.int64)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.savez(data_dir / "toy.npz", X=X, M=M, ts=ts)
    np.savez(data_dir / "toy_windows.npz", train_end=train_end, val_t=val_t, test_t=test_t)
    np.savez(
        data_dir / "toy_populations.npz",
        onset_val=np.zeros((len(val_t), N), dtype=bool),
        steady_val=np.ones((len(val_t), N), dtype=bool),
        onset_test=np.zeros((len(test_t), N), dtype=bool),
        steady_test=np.ones((len(test_t), N), dtype=bool),
        graph_hi=np.array([True, True, False, False, False]),
        graph_lo=np.array([False, False, False, True, True]),
    )
    # Make at least one onset test window on every day so paired_diff over all 5 pops succeeds.
    p = dict(np.load(data_dir / "toy_populations.npz"))
    p["onset_test"][::10, :] = True
    p["steady_test"][::10, :] = False
    np.savez(data_dir / "toy_populations.npz", **p)

    ha_table = naive.historical_average(X, M, ts, train_end)
    ha_val = naive.predict_ha(ha_table, ts, val_t)
    ha_test = naive.predict_ha(ha_table, ts, test_t)
    y_val, _ = harness.targets(X, M, val_t)
    y_test, _ = harness.targets(X, M, test_t)

    # Zero-shot equals true target on h=1..6 and noisy on h=7..12 so weights should favour y0 early and HA late.
    y0_val = np.concatenate([y_val[:, :, :6], ha_val[:, :, 6:] + rng.normal(0, 15.0, (len(val_t), N, 6))], axis=2).astype(np.float32)
    y0_test = np.concatenate([y_test[:, :, :6], ha_test[:, :, 6:] + rng.normal(0, 15.0, (len(test_t), N, 6))], axis=2).astype(np.float32)

    val_cache = tmp_path / "val_cache"
    val_cache.mkdir()
    np.save(val_cache / "t.npy", val_t.astype(np.int32))
    np.save(val_cache / "y0.npy", y0_val)

    res_dir = tmp_path / "results"
    zs_dir = res_dir / "adapter-matrix-bolt-L12" / "bolt-zs-L12"
    ha_dir = res_dir / "hist-avg-toy"
    mc_dir = res_dir / "adapter-extra" / "mlp-cal-bolt-L12-f100-s651"
    for d_ in (zs_dir, ha_dir, mc_dir):
        d_.mkdir(parents=True)
    np.savez(zs_dir / "test_preds.npz", t=test_t, yhat=y0_test)
    np.savez(ha_dir / "test_preds.npz", t=test_t, yhat=ha_test)
    np.savez(mc_dir / "test_preds.npz", t=test_t, yhat=y_test.astype(np.float32))
    for d_ in (zs_dir, ha_dir, mc_dir):
        harness.score(str(d_ / "test_preds.npz"), ds="toy", split="test", data_dir=str(data_dir))

    out_dir = res_dir / "blend-bolt-L12"
    summary = blend_baseline.run(
        val_cache=str(val_cache),
        test_preds=str(zs_dir / "test_preds.npz"),
        ds="toy",
        data=str(data_dir),
        results=str(res_dir),
        out_dir=str(out_dir),
    )
    assert all(w >= 0.9 for w in summary["weights_y0"][:6])
    assert all(w <= 0.1 for w in summary["weights_y0"][6:])
    for fname in ("metrics.json", "day_sums.npz", "val_metrics.json", "val_day_sums.npz", "weights.json", "summary.json", "meta.json"):
        assert os.path.exists(out_dir / fname)
    assert "blend_minus_mlp_cal" in summary["paired_diffs"]
    assert "blend_minus_bolt_zs" in summary["paired_diffs"]
    assert "blend_minus_hist_avg" in summary["paired_diffs"]
    assert json.load(open(out_dir / "meta.json"))["trained_params"] == 12
