"""Failure analysis of the adapters (guide C20; §0.9 rows P3, P4, P9, P10). Pure numpy on saved files.

Conventions. alpha[b, k, i, j] is head k's weight of receiver i on sender j (MaskedGAT). A[j, i] > 0 is the
road edge j -> i, so the upstream neighbours of i are its in-edges, N_I(i) = {j : A[j, i] > 0}, and the
downstream ones its out-edges, N_O(i) = {j : A[i, j] > 0}. A pair linked both ways is in neither set, so
"upstream" and "downstream" are unambiguous; the self-loop is in neither.
"""
import numpy as np

from tgg.eval import stats
from tgg.eval.harness import observed_lookback, targets

ONSET = 0.6
STEP_MIN = 5


def attention_mask(nbr: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """(n, N, N) bool, the mask the adapter used (combine_mask): nbr[i, j] and obs[b, j], or j == i."""
    return (nbr.astype(bool)[None] & obs.astype(bool)[:, None, :]) | np.eye(nbr.shape[0], dtype=bool)[None]


def directions(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(up, down), (N, N) bool: up[i, j] = j -> i only, down[i, j] = i -> j only."""
    e = A > 0
    np.fill_diagonal(e, False)
    return e.T & ~e, e & ~e.T


def attention_row_stats(alpha: np.ndarray, mask: np.ndarray, up: np.ndarray, down: np.ndarray,
                        chunk: int = 50) -> dict[str, np.ndarray]:
    """Per window and receiver, averaged over heads; each value (n, N) float32.

    rel_entropy: H(alpha_i.) / log deg_i over the deg_i allowed senders, NaN where deg_i < 2.
    self, up, down: attention mass on i itself, on N_I(i), on N_O(i).
    up_unif: the upstream share up / (up + down) that uniform weights over the allowed senders would give,
    NaN where i has no allowed upstream or no allowed downstream sender.
    """
    n, K, N, _ = alpha.shape
    out = {k: np.full((n, N), np.nan, np.float32) for k in ("rel_entropy", "self", "up", "down", "up_unif")}
    for s in range(0, n, chunk):
        a, m = alpha[s:s + chunk].astype(np.float64), mask[s:s + chunk]
        a = np.where(m[:, None], a, 0.0)                               # masked senders carry no weight
        deg = m.sum(-1)                                                # (b, N)
        ent = -(a * np.log(np.where(a > 0, a, 1.0))).sum(-1).mean(1)   # (b, N), mean over heads
        with np.errstate(divide="ignore", invalid="ignore"):
            out["rel_entropy"][s:s + chunk] = np.where(deg >= 2, ent / np.log(deg), np.nan)
        am = a.mean(1)                                                 # (b, N, N)
        out["self"][s:s + chunk] = np.diagonal(am, axis1=1, axis2=2)
        out["up"][s:s + chunk] = (am * up[None]).sum(-1)
        out["down"][s:s + chunk] = (am * down[None]).sum(-1)
        nu, nd = (m & up[None]).sum(-1), (m & down[None]).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["up_unif"][s:s + chunk] = np.where((nu > 0) & (nd > 0), nu / (nu + nd), np.nan)
    return out


def window_days(ts: np.ndarray, t: np.ndarray) -> np.ndarray:
    """UTC day of each window's first target step t + 1, as score() uses (Decision 15)."""
    return (ts[np.asarray(t) + 1] // 86400).astype(np.int64)


def day_boot_mean_diff(val: np.ndarray, day: np.ndarray, sel_a: np.ndarray, sel_b: np.ndarray,
                       n: int = stats.N_BOOT, seed: int = stats.SEED) -> tuple[float, float, float]:
    """mean(val[sel_a]) - mean(val[sel_b]) over (n_win, N) arrays, with a 95% day-bootstrap interval.

    One draw of days is shared by both means (paired). NaN values are left out of both.
    """
    ok = np.isfinite(val)
    days, idx = np.unique(day, return_inverse=True)
    sums = []
    for sel in (sel_a & ok, sel_b & ok):
        v = np.where(sel, val, 0.0).sum(1)
        sums.append((np.bincount(idx, v, len(days)), np.bincount(idx, sel.sum(1), len(days))))
    (sa, ca), (sb, cb) = sums
    if ca.sum() == 0 or cb.sum() == 0:
        raise ValueError("a selection is empty")
    w = stats._draws(len(days), n, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (w @ sa) / (w @ ca) - (w @ sb) / (w @ cb)
    boot = boot[np.isfinite(boot)]                                     # a draw with no day of one selection
    return (float(sa.sum() / ca.sum() - sb.sum() / cb.sum()), *stats._interval(boot))


def per_sensor_mae(yhat: np.ndarray, y: np.ndarray, omega: np.ndarray, sel: np.ndarray, h: int = 12) -> np.ndarray:
    """(N,) MAE at horizon h (1..12) over the scored targets in sel (n, N); NaN where a sensor has none."""
    s = omega[:, :, h - 1] & sel
    e = np.where(s, np.abs(yhat[:, :, h - 1] - y[:, :, h - 1]), 0.0).sum(0)
    c = s.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, e / c, np.nan)


def scored_targets(X: np.ndarray, M: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(y, omega), each (n, N, H): targets and the scored set of score() (observed target and lookback)."""
    y, m = targets(X, M, t)
    return y, m & observed_lookback(M, t)[..., None]


def level_gap(X: np.ndarray, M: np.ndarray, train_end: int, nbr: np.ndarray) -> np.ndarray:
    """(N,) g_i = |xbar_i - mean_{j in N(i), j != i} xbar_j|, xbar the mean observed training speed; NaN
    for a sensor without neighbours (notes §5.4)."""
    m = M[:train_end].astype(bool)
    xbar = np.where(m, X[:train_end], 0).sum(0) / m.sum(0)
    W = nbr.astype(bool) & ~np.eye(len(xbar), dtype=bool)
    k = W.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 0, np.abs(xbar - (W @ xbar) / k), np.nan)


def pick_events(err60: np.ndarray, onset: np.ndarray, day: np.ndarray, k: int = 5) -> list[tuple[int, int]]:
    """The frozen C20 rule (configs/prereg.yaml): the k largest 60-min zero-shot errors on P_onset, at most
    one per day. err60 (n, N) with NaN where not scored; returns (window index, sensor) pairs."""
    e = np.where(onset & np.isfinite(err60), err60, -np.inf).ravel()
    picked, used = [], set()
    for f in np.argsort(-e, kind="stable"):
        if e[f] == -np.inf or len(picked) == k:
            break
        b, i = divmod(int(f), err60.shape[1])
        if day[b] not in used:
            used.add(day[b])
            picked.append((b, i))
    return picked


def onset_events(X: np.ndarray, M: np.ndarray, v: np.ndarray, t: np.ndarray, L: int = 12, H: int = 12,
                 min_steps: int = 1) -> np.ndarray:
    """(E, 2) int array of (tau, i): sensor i's observed speed at step tau is below 0.6 v_i and every observed
    reading in tau-L .. tau-1 (at least one) is at or above it (notes §5.10). Only steps whose forecasts
    from all H earlier windows tau-H .. tau-1 are in t (consecutive window ids) are kept. min_steps > 1 keeps
    only sustained drops: every observed reading in tau .. tau+min_steps-1 is below 0.6 v_i."""
    tau = np.arange(t[0] + H, t[-1] + 2)
    thr = ONSET * v[None, :]
    below = M[tau].astype(bool) & (X[tau] < thr)
    lb = tau[:, None] - np.arange(1, L + 1)[None, :]
    ml = M[lb].astype(bool)
    free = np.where(ml, X[lb] >= thr[:, None, :], True).all(1) & ml.any(1)
    if min_steps > 1:
        tau = tau[tau + min_steps <= len(X)]
        below, free = below[:len(tau)], free[:len(tau)]
        nx = tau[:, None] + np.arange(1, min_steps)[None, :]
        below &= np.where(M[nx].astype(bool), X[nx] < thr[:, None, :], True).all(1)
    r, i = np.nonzero(below & free)
    return np.stack([tau[r], i], 1)


def lead_times(yhat: np.ndarray, t: np.ndarray, events: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(E,) minutes: counting back from the onset, 5 h for the largest h in 1..12 such that every forecast
    for the onset step issued at windows tau - h .. tau - 1 is below 0.6 v_i; NaN if the forecast issued
    at tau - 1 is not (never flagged). The run must be unbroken: a single early forecast below the line,
    from a lookback that still held an earlier jam, is not a warning of this onset."""
    if not np.array_equal(t, np.arange(t[0], t[0] + len(t))):
        raise AssertionError("window ids must be consecutive")
    H = yhat.shape[-1]
    tau, i = events[:, 0], events[:, 1]
    h = np.arange(1, H + 1)
    f = yhat[(tau[:, None] - h[None] - t[0]), i[:, None], h[None] - 1]  # (E, H)
    flagged = f < ONSET * v[i][:, None]
    best = np.cumprod(flagged, axis=1).sum(1)                         # length of the unbroken run from h = 1
    return np.where(best > 0, STEP_MIN * best, np.nan)
