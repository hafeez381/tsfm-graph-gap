import numpy as np

from tgg.eval import failure as fa


def test_uniform_attention_has_relative_entropy_one_and_directions():
    # 3 sensors, edges 0 -> 2 (upstream of 2) and 2 -> 1 (downstream of 2); 1 <-> 0 both ways (neither set)
    A = np.zeros((3, 3), np.float32)
    A[0, 2] = A[2, 1] = A[0, 1] = A[1, 0] = 1
    up, down = fa.directions(A)
    assert up[2, 0] and down[2, 1] and not up[1, 0] and not down[1, 0] and not up.diagonal().any()
    nbr = np.ones((3, 3), bool)
    mask = fa.attention_mask(nbr, np.ones((1, 3), bool))
    alpha = np.full((1, 2, 3, 3), 1 / 3)
    s = fa.attention_row_stats(alpha, mask, up, down)
    assert np.allclose(s["rel_entropy"], 1) and np.allclose(s["self"], 1 / 3)
    assert np.isclose(s["up"][0, 2], 1 / 3) and np.isclose(s["down"][0, 2], 1 / 3)
    assert np.isclose(s["up_unif"][0, 2], 0.5) and np.isnan(s["up_unif"][0, 0])


def test_one_hot_attention_has_relative_entropy_zero_and_lonely_row_is_nan():
    nbr = np.ones((3, 3), bool)
    obs = np.array([[True, True, False]])                              # sensor 2 unobserved: no one reads it
    mask = fa.attention_mask(nbr, obs)
    alpha = np.zeros((1, 1, 3, 3))
    alpha[0, 0, :, 0] = 1.0                                            # every receiver reads sensor 0 only
    alpha[0, 0, 2] = [0, 0, 1.0]
    alpha[0, 0, 2, 2] = 1.0
    nbr2 = np.eye(3, dtype=bool)
    s = fa.attention_row_stats(alpha, fa.attention_mask(nbr2, obs), *fa.directions(np.zeros((3, 3))))
    assert np.isnan(s["rel_entropy"]).all()                            # degree 1 everywhere
    s = fa.attention_row_stats(alpha, mask, *fa.directions(np.zeros((3, 3))))
    assert np.isclose(s["rel_entropy"][0, 0], 0) and np.isclose(s["rel_entropy"][0, 1], 0)


def test_day_bootstrap_recovers_constant_difference():
    rng = np.random.default_rng(0)
    n, N = 48, 4
    day = np.repeat(np.arange(12), 4)
    val = rng.uniform(0, 1, (n, N))
    a = np.zeros((n, N), bool)
    a[:, :2] = True
    val[:, :2] = val[:, 2:] + 0.25
    d, lo, hi = fa.day_boot_mean_diff(val, day, a, ~a)
    assert np.isclose(d, 0.25) and np.isclose(lo, 0.25) and np.isclose(hi, 0.25)


def test_level_gap_and_per_sensor_mae():
    X = np.array([[10, 20, 30]] * 4, np.float32)
    M = np.ones_like(X, np.uint8)
    nbr = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)
    assert np.allclose(fa.level_gap(X, M, 4, nbr), [10, 0, 10])
    y = np.zeros((2, 3, 12))
    yhat = np.ones((2, 3, 12))
    omega = np.ones((2, 3, 12), bool)
    sel = np.array([[True, True, False], [True, False, False]])
    assert np.allclose(fa.per_sensor_mae(yhat, y, omega, sel)[:2], 1) and np.isnan(fa.per_sensor_mae(yhat, y, omega, sel)[2])


def test_pick_events_one_per_day():
    err = np.array([[9.0, 1], [8, 2], [7, 3], [1, 6]])
    onset = np.ones_like(err, bool)
    onset[0, 0] = False
    day = np.array([0, 0, 1, 2])
    assert fa.pick_events(err, onset, day, k=3) == [(1, 0), (2, 0), (3, 1)]


def test_onset_event_and_lead_time():
    T, N = 60, 1
    v = np.array([100.0])
    X = np.full((T, N), 100.0)
    X[40:] = 30.0                                                      # onset at step 40
    M = np.ones((T, N), np.uint8)
    t = np.arange(20, 50)
    ev = fa.onset_events(X, M, v, t)
    assert ev.tolist() == [[40, 0]]
    X2 = X.copy()
    X2[41:] = 100.0                                                    # a one-step dip is not sustained
    assert fa.onset_events(X2, M, v, t).tolist() == [[40, 0]] and len(fa.onset_events(X2, M, v, t, min_steps=3)) == 0
    assert fa.onset_events(X, M, v, t, min_steps=3).tolist() == [[40, 0]]
    yhat = np.full((len(t), N, 12), 100.0)
    for h in (1, 2, 3, 4, 9):                                          # unbroken run h = 1..4, stray flag at 9
        yhat[40 - h - 20, 0, h - 1] = 50.0
    assert fa.lead_times(yhat, t, ev, v).tolist() == [20.0]
    yhat[40 - 1 - 20, 0, 0] = 100.0                                    # the last forecast misses: never flagged
    assert np.isnan(fa.lead_times(yhat, t, ev, v)).all()
    assert np.isnan(fa.lead_times(np.full_like(yhat, 100.0), t, ev, v)).all()


def test_attention_stats_smoke(tmp_path):
    from scripts import attention_stats
    meta = attention_stats.run("smoke", "gat-bolt-L12-f100-s651", None, "data", str(tmp_path / "cache"), str(tmp_path / "res"))
    z = np.load(tmp_path / "res" / "_smoke_attn" / "attn_stats.npz")
    assert meta["n_windows"] == len(z["t"]) > 0 and z["rel_entropy"].shape == (len(z["t"]), 10)
    assert np.all(z["self"] + z["up"] + z["down"] <= 1 + 1e-5)
