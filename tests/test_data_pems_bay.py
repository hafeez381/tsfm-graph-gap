"""Guide C17 checks on the built PeMS-Bay files (run scripts.build_data --dataset pems_bay first; skipped otherwise)."""
import os

import numpy as np
import pytest

D = os.environ.get("TGG_DATA", "data")
pytestmark = pytest.mark.skipif(not os.path.exists(f"{D}/pems_bay.npz"), reason="build pems_bay first")


def test_shapes_mask_and_fill():
    d = np.load(f"{D}/pems_bay.npz")
    X, M, Xf = d["X"], d["M"], d["X_filled"]
    assert X.shape == (52_128, 325)                      # tsl's grid; P gives 52,116 (guide §0.5)
    assert (X[M == 0] == 0).all() and (X[M == 1] > 0).all()
    assert (Xf[M == 1] == X[M == 1]).all()
    first = M.argmax(0)                                  # zeros after a sensor's first reading are forward-filled
    after = np.arange(len(M))[:, None] >= first[None, :]
    assert (Xf[(M == 0) & after] > 0).all()
    assert (np.diff(d["ts"]) == 300).all()


def test_graph():
    g = np.load(f"{D}/pems_bay_graph.npz")
    A, nbr = g["A"], g["nbr"]
    assert abs(int((A > 0).sum()) - 2369) <= 0.05 * 2369   # Decision 2 enforcement point
    assert np.median(nbr.sum(1)) <= 40
    assert nbr.diagonal().all() and (nbr == nbr.T).all()
