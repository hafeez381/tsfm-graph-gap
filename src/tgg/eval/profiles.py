"""Weekly speed profile correlations and road-graph hop distances (guide §0.9 P17).

Compares each sensor's top-k learned neighbours against its road neighbours N(i) \\ {i} and k random
sensors by Pearson correlation of training-only observed mean weekly speed profiles, and measures the
road-graph hop distances of learned neighbours.
"""
import numpy as np
from scipy.sparse.csgraph import shortest_path

from tgg.baselines import naive
from tgg.eval import stats


def weekly_profiles(X: np.ndarray, M: np.ndarray, ts: np.ndarray, train_end: int) -> np.ndarray:
    """(2016, N) float64 mean observed speed per slot of the week from training steps < train_end only.

    Slots with no observed training reading for a sensor are NaN (no fallback imputation).
    """
    steps = np.arange(train_end)
    naive.assert_train_only_fit(steps, train_end)
    slot = naive.week_slot(ts[steps])
    x = X[steps].astype(np.float64)
    m = M[steps].astype(np.float64)
    N = X.shape[1]
    total = np.zeros((naive.SLOTS, N), dtype=np.float64)
    count = np.zeros((naive.SLOTS, N), dtype=np.float64)
    np.add.at(total, slot, x * m)
    np.add.at(count, slot, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, total / count, np.nan)


def profile_corr_matrix(profiles: np.ndarray) -> np.ndarray:
    """(N, N) float64 pairwise Pearson correlation across slots (axis 0), using pairwise-complete finite slots."""
    P = np.asarray(profiles, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError(f"expected 2-D profiles (S, N), got {P.shape}")
    S, N = P.shape
    if np.isfinite(P).all():
        centered = P - P.mean(axis=0, keepdims=True)
        norms = np.sqrt((centered ** 2).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            C = (centered.T @ centered) / np.outer(norms, norms)
        C = np.clip(C, -1.0, 1.0)
        valid = norms > 0
        C[~valid, :] = np.nan
        C[:, ~valid] = np.nan
        np.fill_diagonal(C, np.where(valid, 1.0, np.nan))
        return C

    C = np.full((N, N), np.nan, dtype=np.float64)
    fin = np.isfinite(P)
    for i in range(N):
        if fin[:, i].sum() >= 2 and np.std(P[fin[:, i], i]) > 0:
            C[i, i] = 1.0
        for j in range(i + 1, N):
            ok = fin[:, i] & fin[:, j]
            if ok.sum() < 2:
                continue
            xi, xj = P[ok, i], P[ok, j]
            ci, cj = xi - xi.mean(), xj - xj.mean()
            denom = float(np.sqrt((ci ** 2).sum() * (cj ** 2).sum()))
            if denom > 0:
                r = float(np.clip((ci @ cj) / denom, -1.0, 1.0))
                C[i, j] = C[j, i] = r
    return C


def road_hop_distances(nbr: np.ndarray) -> np.ndarray:
    """(N, N) float64 all-pairs shortest-path hop distances on the undirected road graph (nbr without self-loops)."""
    N = nbr.shape[0]
    adj = np.asarray(nbr, dtype=bool) & ~np.eye(N, dtype=bool)
    return shortest_path(adj.astype(np.int8), directed=False, unweighted=True)


def random_neighbours(N: int, k: int = 10, seed: int = stats.SEED) -> np.ndarray:
    """(N, N) bool mask with k random distinct off-diagonal neighbours per sensor (no self-loops)."""
    if k < 1 or k >= N:
        raise ValueError(f"k={k} must be in [1, N-1] for N={N}")
    rng = np.random.default_rng(seed)
    mask = np.zeros((N, N), dtype=bool)
    all_idx = np.arange(N)
    for i in range(N):
        pool = all_idx[all_idx != i]
        mask[i, rng.choice(pool, size=k, replace=False)] = True
    return mask


def offdiag_mask(mask: np.ndarray) -> np.ndarray:
    """Return a copy of boolean mask (N, N) with the diagonal cleared."""
    m = np.asarray(mask, dtype=bool).copy()
    np.fill_diagonal(m, False)
    return m


def per_sensor_means(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(N,) float64 per-sensor mean of values[i, j] over j where mask[i, j] is True (NaN if empty)."""
    N = values.shape[0]
    out = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        v = values[i, mask[i]]
        v = v[np.isfinite(v)]
        if v.size:
            out[i] = float(v.mean())
    return out


def distribution_stats(x: np.ndarray) -> dict:
    """Mean, median, quartiles and finite count of a 1-D array."""
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "median": None, "q25": None, "q75": None, "n": 0}
    q25, med, q75 = np.percentile(v, [25.0, 50.0, 75.0])
    return {
        "mean": float(v.mean()),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "n": int(v.size),
    }


def bootstrap_sensor_diff(
    a: np.ndarray,
    b: np.ndarray,
    n: int = stats.N_BOOT,
    seed: int = stats.SEED,
    ci: float = stats.CI,
) -> dict:
    """Paired bootstrap over sensors of mean(a_i - b_i) for sensors where both a_i and b_i are finite."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if d.size == 0:
        raise ValueError("no sensors with finite values in both arrays")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = stats._interval(boot, ci=ci)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n_sensors": int(d.size)}


def hop_summary(dist: np.ndarray, mask: np.ndarray) -> dict:
    """Distribution of undirected road-graph hop distances for pairs selected by `mask`."""
    d = np.asarray(dist[mask], dtype=np.float64)
    n_pairs = int(d.size)
    fin = np.isfinite(d)
    reach = d[fin]
    n_reach = int(reach.size)
    n_unreach = n_pairs - n_reach
    hist = {str(int(h)): int((reach == h).sum()) for h in sorted(np.unique(reach))}
    if n_unreach:
        hist["inf"] = n_unreach
    rstats = distribution_stats(reach)
    return {
        "n_pairs": n_pairs,
        "n_reachable": n_reach,
        "n_unreachable": n_unreach,
        "share_unreachable": float(n_unreach / n_pairs) if n_pairs else None,
        "share_1hop": float((reach == 1).sum() / n_pairs) if n_pairs else None,
        "share_2hop": float((reach == 2).sum() / n_pairs) if n_pairs else None,
        "share_3hop": float((reach == 3).sum() / n_pairs) if n_pairs else None,
        "share_ge4hop": float((reach >= 4).sum() / n_pairs) if n_pairs else None,
        "reachable_mean": rstats["mean"],
        "reachable_median": rstats["median"],
        "reachable_q25": rstats["q25"],
        "reachable_q75": rstats["q75"],
        "histogram": hist,
    }
