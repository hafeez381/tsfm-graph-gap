"""CacheDataset: one item = one window, all N sensors (guide C12)."""
import os

import numpy as np
from torch.utils.data import Dataset

from tgg.baselines.naive import week_slot
from tgg.tsfm import cache

H = 12
N_CAL = 3 * H                       # P1: sin and cos of the time of day of the H target slots, and the HA forecast
CAL_PARTS = {"all": 3 * H, "tod": 2 * H, "ha": H}


def cal_dim(parts: str = "all") -> int:
    """Feature dimension of the calendar input for P15 (--cal-parts {all,tod,ha})."""
    if parts not in CAL_PARTS:
        raise ValueError(f"unknown cal_parts {parts!r}, expected one of {tuple(CAL_PARTS)}")
    return CAL_PARTS[parts]


def calendar_features(ts: np.ndarray, t: int, ha_table: np.ndarray | None, y0: np.ndarray,
                      s: np.ndarray, parts: str = "all") -> np.ndarray:
    """Extra input of guide C24 P1 / P15 for window t:
    - parts='tod' (N, 2H): sin and cos of the time of day of target slots t+1 .. t+H (same for every sensor)
    - parts='ha'  (N, H): historical-average correction in the head's units, (ha - y0) / s
    - parts='all' (N, 3H): [tod, (ha - y0) / s], bit-identical to the original P1 input.
    Reads only the timestamps of the target slots and ha_table (fitted on training steps only),
    never a target value."""
    cal_dim(parts)
    future = t + np.arange(1, H + 1)
    if parts in ("all", "tod"):
        phase = 2 * np.pi * (ts[future] % 86400) / 86400
        tod = np.broadcast_to(np.concatenate([np.sin(phase), np.cos(phase)])[None, :], (len(s), 2 * H))
        if parts == "tod":
            return tod.astype(np.float32)
    ha = ha_table[week_slot(ts[future])].T                          # (N, H)
    ha_corr = (ha - y0) / s[:, None]
    if parts == "ha":
        return ha_corr.astype(np.float32)
    return np.concatenate([tod, ha_corr], axis=1).astype(np.float32)


def assert_ids_in_split(t_all: np.ndarray, ids: np.ndarray, pos: np.ndarray) -> None:
    """Raise unless every requested window id is exactly present in the split's cache, in order."""
    if not np.array_equal(t_all[pos], ids):
        raise AssertionError("requested window ids are not a subset of this split's cache")


class CacheDataset(Dataset):
    """A memory-mapped encoder cache (guide §6.2), restricted to `ids` (e.g. a fraction_block of the
    training split; None for the whole split). One item holds `h` (N, d), `y0` (N, H), `s` (N,),
    `obs` (N,), and the target `y` (N, H) and mask `m` (N, H) from the raw X, M (never X_filled).
    With cal = (ts, ha_table) an item also holds `c` (N, N_CAL), the calendar input of P1."""

    def __init__(self, cache_dir: str, split: str, X: np.ndarray, M: np.ndarray, ids: np.ndarray | None = None,
                 cal: tuple[np.ndarray, np.ndarray] | None = None):
        self.arrays = cache.open_memmap_dir(os.path.join(cache_dir, split))
        t_all = np.asarray(self.arrays["t"])
        if ids is None:
            self.pos = np.arange(len(t_all))
        else:
            self.pos = np.searchsorted(t_all, ids)
            assert_ids_in_split(t_all, ids, self.pos)
        self.t = t_all
        self.X, self.M = X, M
        self.cal = cal

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, idx: int) -> dict:
        p = self.pos[idx]
        t = int(self.t[p])
        future = t + np.arange(1, H + 1)
        obs = np.asarray(self.arrays["obs"][p])
        y = self.X[future].T.astype(np.float32)                      # (N, H), raw X, never X_filled
        m = self.M[future].T.astype(bool) & obs[:, None]             # also excluded if the lookback was empty
        item = {
            "h": np.asarray(self.arrays["h"][p]).astype(np.float32),
            "y0": np.asarray(self.arrays["y0"][p]).astype(np.float32),
            "s": np.asarray(self.arrays["s"][p]).astype(np.float32),
            "obs": obs,
            "y": y,
            "m": m,
            "t": t,
        }
        if self.cal is not None:
            parts = self.cal[2] if len(self.cal) == 3 else "all"
            item["c"] = calendar_features(self.cal[0], t, self.cal[1], item["y0"], item["s"], parts=parts)
        return item
