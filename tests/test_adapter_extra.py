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
