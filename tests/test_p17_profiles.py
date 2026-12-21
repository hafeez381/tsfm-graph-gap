"""Unit tests for P17 learned-neighbour weekly profile and hop-distance helpers."""
import numpy as np
import pytest
from scipy.stats import pearsonr

from tgg.baselines import naive
from tgg.eval import profiles


def test_weekly_profiles_train_only_and_observed_only():
    T, N = 200, 2
    ts = (1_330_000_000 + 300 * np.arange(T)).astype(np.int64)
    X = np.full((T, N), 50.0, dtype=np.float32)
    M = np.ones((T, N), dtype=np.uint8)
    train_end = 100
    # Poison validation/test steps and masked training steps.
    X[train_end:, :] = 999.0
    X[0, 0] = 0.0
    M[0, 0] = 0
    X[1, 0] = 70.0

    prof = profiles.weekly_profiles(X, M, ts, train_end)
    assert prof.shape == (naive.SLOTS, N)
    s0 = int(naive.week_slot(ts[0:1])[0])
    s1 = int(naive.week_slot(ts[1:2])[0])
    assert np.isnan(prof[s0, 0])                 # unobserved training slot stays NaN
    assert prof[s1, 0] == pytest.approx(70.0)
    assert np.nanmax(prof) <= 70.0               # never reads steps >= train_end


def test_profile_corr_matrix_matches_scipy_with_and_without_nans():
    rng = np.random.default_rng(7)
    P = rng.normal(50.0, 8.0, (120, 5))
    P[:, 1] = 2.0 * P[:, 0] + 3.0                # correlation +1
    P[:, 2] = -1.5 * P[:, 0] + 10.0              # correlation -1
    C = profiles.profile_corr_matrix(P)
    assert C[0, 1] == pytest.approx(1.0)
    assert C[0, 2] == pytest.approx(-1.0)
    for i in range(5):
        for j in range(5):
            assert C[i, j] == pytest.approx(pearsonr(P[:, i], P[:, j]).statistic, abs=1e-12)

    P_nan = P.copy()
    P_nan[:15, 0] = np.nan
    P_nan[10:25, 3] = np.nan
    C_nan = profiles.profile_corr_matrix(P_nan)
    ok = np.isfinite(P_nan[:, 0]) & np.isfinite(P_nan[:, 3])
    assert C_nan[0, 3] == pytest.approx(pearsonr(P_nan[ok, 0], P_nan[ok, 3]).statistic, abs=1e-12)
    assert C_nan[3, 0] == pytest.approx(C_nan[0, 3], abs=1e-12)


def test_road_hop_distances_and_hop_summary():
    # Line graph 0-1-2-3 plus isolated node 4.
    nbr = np.eye(5, dtype=bool)
    for u, v in ((0, 1), (1, 2), (2, 3)):
        nbr[u, v] = nbr[v, u] = True
    dist = profiles.road_hop_distances(nbr)
    assert dist[0, 0] == 0.0
    assert dist[0, 1] == 1.0
    assert dist[0, 2] == 2.0
    assert dist[0, 3] == 3.0
    assert np.isinf(dist[0, 4])

    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 1] = True                            # 1 hop
    mask[0, 3] = True                            # 3 hops
    mask[0, 4] = True                            # inf
    hs = profiles.hop_summary(dist, mask)
    assert hs["n_pairs"] == 3
    assert hs["n_reachable"] == 2
    assert hs["n_unreachable"] == 1
    assert hs["share_1hop"] == pytest.approx(1 / 3)
    assert hs["share_3hop"] == pytest.approx(1 / 3)
    assert hs["reachable_mean"] == pytest.approx(2.0)
    assert hs["histogram"] == {"1": 1, "3": 1, "inf": 1}


def test_random_neighbours_and_bootstrap_sensor_diff():
    m = profiles.random_neighbours(20, k=10, seed=651)
    assert not np.diag(m).any()
    assert (m.sum(axis=1) == 10).all()
    assert np.array_equal(m, profiles.random_neighbours(20, k=10, seed=651))

    a = np.array([0.8, 0.7, 0.9, 0.85, 0.75, 0.6])
    b = np.array([0.3, 0.2, 0.4, np.nan, 0.25, 0.1])
    res = profiles.bootstrap_sensor_diff(a, b, n=500, seed=651)
    assert res["n_sensors"] == 5
    assert res["diff"] == pytest.approx(0.5)
    assert res["lo"] == pytest.approx(0.5) and res["hi"] == pytest.approx(0.5)
