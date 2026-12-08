"""Test-time sensor dropout and edge removal (guide C19, Decision 16), and the P7 blind windows.

Every draw comes from one generator seeded 651, taken in the fixed order of SETTINGS x 3 draws, so a
setting's draws are the same for every model (the comparison is paired).
"""
import numpy as np
import torch
from torch import nn

from tgg.eval.harness import observed_lookback

SEED, N_DRAWS = 651, 3
SETTINGS = (("drop", 0.10), ("drop", 0.25), ("drop", 0.50), ("edge", 0.25), ("edge", 0.50))


def setting_name(kind: str, frac: float) -> str:
    return f"{kind}{int(round(frac * 100))}"


def drop_sensors(N: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    """(N,) bool, True for the round(frac * N) sensors that go silent."""
    dropped = np.zeros(N, dtype=bool)
    dropped[rng.choice(N, int(round(frac * N)), replace=False)] = True
    return dropped


def remove_edges(nbr: np.ndarray, frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Remove round(frac * E) of the E undirected off-diagonal edges of the union graph nbr | nbr.T, in
    symmetric pairs. Returns (nbr' (N, N) bool, removed (k, 2) pairs i < j). The diagonal is kept."""
    u = np.triu(nbr | nbr.T, 1)
    pairs = np.argwhere(u)
    removed = pairs[rng.choice(len(pairs), int(round(frac * len(pairs))), replace=False)]
    out = nbr.copy()
    out[removed[:, 0], removed[:, 1]] = out[removed[:, 1], removed[:, 0]] = False
    return out, removed


def draws(N: int, nbr: np.ndarray, seed: int = SEED, n_draws: int = N_DRAWS) -> list[dict]:
    """Every (setting, draw) of Decision 16 from one generator, in SETTINGS order. Each item holds
    name, draw, and either `dropped` (N,) or `nbr` (N, N) with `removed` pairs."""
    rng, out = np.random.default_rng(seed), []
    for kind, frac in SETTINGS:
        for k in range(n_draws):
            item = {"setting": setting_name(kind, frac), "kind": kind, "frac": frac, "draw": k}
            if kind == "drop":
                item["dropped"] = drop_sensors(N, frac, rng)
            else:
                item["nbr"], item["removed"] = remove_edges(nbr, frac, rng)
            out.append(item)
    return out


def adapter_mask(variant_mask: torch.Tensor, dropped: np.ndarray) -> torch.Tensor:
    """The variant mask with every dropped sensor's column set to False; combine_mask adds the diagonal
    back, so a dropped sensor still reads itself but no one reads it (Decision 16)."""
    m = variant_mask.clone()
    m[:, torch.from_numpy(dropped).to(m.device)] = False
    return m


def remove_pairs(A: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """Graph WaveNet's directed weights A with the removed undirected edges zeroed in both directions."""
    out = A.copy()
    out[removed[:, 0], removed[:, 1]] = out[removed[:, 1], removed[:, 0]] = 0
    return out


class GWNMasked(nn.Module):
    """GraphWaveNetModel with `dropped` sensors silenced as senders (Decision 16): their edges are
    removed from edge_index in both directions and their rows and columns of the learned adjacency
    are zeroed. forward(x, edge_index, edge_weight) has the wrapped model's signature."""

    def __init__(self, model: nn.Module, dropped: np.ndarray):
        super().__init__()
        self.model = model
        self.register_buffer("keep", torch.from_numpy(~np.asarray(dropped, dtype=bool)))

    def forward(self, x, edge_index, edge_weight=None):
        keep = self.keep.to(edge_index.device)
        e = keep[edge_index[0]] & keep[edge_index[1]]
        k = keep.float()
        learned = type(self.model).get_learned_adj
        self.model.get_learned_adj = lambda: learned(self.model) * (k[:, None] * k[None, :])
        try:
            return self.model(x, edge_index[:, e], None if edge_weight is None else edge_weight[e])
        finally:
            del self.model.get_learned_adj


def blind_windows(M: np.ndarray, t: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """(n, N) bool P_blind (guide §0.9 row P7): sensor windows whose own 12-step lookback has no
    observed reading while at least one graph neighbour (self excluded) has one."""
    own = observed_lookback(M, t)
    off = nbr & ~np.eye(len(nbr), dtype=bool)
    return ~own & ((own.astype(np.float32) @ off.T.astype(np.float32)) > 0)


def sensor_mean_speed(X: np.ndarray, M: np.ndarray, train_end: int) -> np.ndarray:
    """(N,) mean observed training speed per sensor: the P7 fallback for s_i."""
    x, m = X[:train_end].astype(np.float64), M[:train_end].astype(np.float64)
    return ((x * m).sum(0) / np.maximum(m.sum(0), 1)).astype(np.float32)
