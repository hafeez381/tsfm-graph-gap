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


# ---- P8: 2- and 3-hop neighbourhoods of the symmetric road graph ----

def _path_graph(n=N):
    """A path 0-1-2-...: k hops reach exactly |i - j| <= k."""
    i = torch.arange(n)
    return (i[:, None] - i[None, :]).abs() <= 1


def test_hop_masks_grow_and_match_graph_distance():
    from tgg.adapter.model import hop_mask
    nbr = _path_graph()
    i = torch.arange(N)
    mk = masks(nbr)
    assert torch.equal(hop_mask(nbr, 1), nbr)                             # the 1-hop point is job J12's GAT
    for k, name in ((2, "gat-hop2"), (3, "gat-hop3")):
        assert torch.equal(mk[name], (i[:, None] - i[None, :]).abs() <= k)
    r = _nbr()                                                            # any graph: 1 ⊆ 2 ⊆ 3, strictly where it can grow
    g = torch.zeros(N, N, dtype=torch.bool)
    g[0, 1] = g[1, 0] = g[1, 2] = g[2, 1] = True
    g |= torch.eye(N, dtype=torch.bool)
    for graph in (r, g, _path_graph()):
        m1, m2, m3 = graph, masks(graph)["gat-hop2"], masks(graph)["gat-hop3"]
        assert (m1 <= m2).all() and (m2 <= m3).all() and torch.equal(m2, m2.T)
    assert masks(g)["gat-hop2"][0, 2] and not g[0, 2]


def test_hop_variant_only_reads_its_neighbourhood():
    nbr = _path_graph()
    g = torch.Generator().manual_seed(2)
    h, y0, s = torch.randn(1, N, D, generator=g), torch.randn(1, N, H, generator=g), torch.ones(1, N)
    m = combine_mask(masks(nbr)["gat-hop2"], torch.ones(1, N, dtype=torch.bool))
    a = Adapter(d=D)
    torch.nn.init.normal_(a.Wg.weight)
    y, _ = a(h, y0, s, m)
    h2 = h.clone()
    h2[0, 5] += 1.0                                                       # sensor 5 is 3 hops from sensor 2
    y2, _ = a(h2, y0, s, m)
    assert torch.equal(y[0, 2], y2[0, 2]) and not torch.equal(y[0, 3], y2[0, 3])


# ---- P5: learned top-10 adjacency ----

def test_learned_mask_has_exactly_k_plus_self_per_row_and_attention_stays_inside():
    n, B = 30, 2
    a = Adapter(d=D, n_nodes=n)
    lm = a.learned_mask()
    assert lm.shape == (n, n) and (lm.sum(1) == 11).all() and lm.diagonal().all()
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in Adapter(d=D).parameters()) + 2 * n * 10
    g = torch.Generator().manual_seed(3)
    h, y0, s = torch.randn(B, n, D, generator=g), torch.randn(B, n, H, generator=g), torch.ones(B, n)
    full = combine_mask(masks(torch.eye(n, dtype=torch.bool))["gat-learned"], torch.ones(B, n, dtype=torch.bool))
    yhat, alpha = a(h, y0, s, full)
    assert torch.equal(yhat, y0)                                          # A3 still holds
    assert (alpha[:, :, ~lm] == 0).all()
    torch.testing.assert_close(alpha.sum(-1), torch.ones_like(alpha.sum(-1)))


def test_learned_adjacency_gets_gradients():
    n = 30
    a = Adapter(d=D, n_nodes=n)
    torch.nn.init.normal_(a.Wg.weight)
    g = torch.Generator().manual_seed(4)
    h, y0 = torch.randn(2, n, D, generator=g), torch.randn(2, n, H, generator=g)
    full = combine_mask(torch.ones(n, n, dtype=torch.bool), torch.ones(2, n, dtype=torch.bool))
    a(h, y0, torch.ones(2, n), full)[0].abs().sum().backward()
    assert a.E1.grad.abs().sum() > 0 and a.E2.grad.abs().sum() > 0


# ---- Ablation 1: two GAT layers ----

def test_two_layer_adapter_has_42060_params_and_starts_at_zero_shot():
    assert sum(p.numel() for p in Adapter(layers=2).parameters()) == 42060      # 37,836 + m^2 + 2m
    nbr = _path_graph()
    g = torch.Generator().manual_seed(5)
    h, y0, s = torch.randn(1, N, D, generator=g), torch.randn(1, N, H, generator=g), torch.ones(1, N)
    m = combine_mask(masks(nbr)["gat"], torch.ones(1, N, dtype=torch.bool))
    a = Adapter(d=D, layers=2)
    assert torch.equal(a(h, y0, s, m)[0], y0)
    torch.nn.init.normal_(a.Wg.weight)
    y = a(h, y0, s, m)[0]
    h2 = h.clone()
    h2[0, 4] += 1.0                                                       # 2 hops from sensor 2: now read, 3 hops is not
    y2 = a(h2, y0, s, m)[0]
    assert not torch.equal(y[0, 2], y2[0, 2]) and torch.equal(y[0, 1], y2[0, 1])


# ---- GATv2 (§0.9 row P3 fired) ----

def test_gatv2_params_mask_and_zero_shot_start():
    assert sum(p.numel() for p in Adapter(gatv2=True).parameters()) == 37836 - 4 * 16   # one a per head, not two
    nbr = _path_graph()
    g = torch.Generator().manual_seed(6)
    h, y0, s = torch.randn(2, N, D, generator=g), torch.randn(2, N, H, generator=g), torch.ones(2, N)
    m = combine_mask(masks(nbr)["gatv2"], torch.ones(2, N, dtype=torch.bool))
    a = Adapter(d=D, gatv2=True)
    yhat, alpha = a(h, y0, s, m)
    assert torch.equal(yhat, y0) and alpha.shape == (2, 4, N, N)
    assert (alpha[:, :, ~nbr] == 0).all()
    torch.testing.assert_close(alpha.sum(-1), torch.ones(2, 4, N))
    torch.nn.init.normal_(a.Wg.weight)
    h2 = h.clone()
    h2[0, 5] += 1.0                                                       # 2 hops from sensor 3: not read
    assert torch.equal(a(h, y0, s, m)[0][0, 3], a(h2, y0, s, m)[0][0, 3])


def test_gatv2_training_starts_at_zero_shot(tmp_path):
    X, M = _data()
    train_t, val_t = np.arange(20, 60, dtype=np.int64), np.arange(100, 140, dtype=np.int64)
    cache_dir = _fake_cache(tmp_path, X, M, {"train": train_t, "val": val_t})
    out = train({"cache_dir": cache_dir, "variant": "gatv2", "X": X, "M": M, "train_ids": train_t, "nbr": _nbr(),
                 "d": D, "eval_every": 1000, "max_steps": 1})
    future = val_t[:, None] + np.arange(1, H + 1)
    zs = masked_mae(X[future].transpose(0, 2, 1), np.repeat(X[val_t][:, :, None], H, 2),
                    M[future].transpose(0, 2, 1).astype(bool))
    assert abs(out["history"][0]["val_mae"] - zs) < 1e-4 and "gat.a" in out["best_state"]


# ---- kernels run on without the Hugging Face secret ----

def test_no_hf_secret_returns_none_and_kernels_do_not_exit_on_it(capsys):
    import glob
    from tgg.ckpt import kaggle_hf_repo
    assert kaggle_hf_repo() is None                                       # no kaggle_secrets off Kaggle
    assert "WARNING" in capsys.readouterr().out
    kernels = glob.glob("kaggle/kernels/adapter-extra-*/run.py")
    assert len(kernels) == 5
    for k in kernels:
        src = open(k).read()
        assert "HF_REPO = kaggle_hf_repo()" in src and "HF_ARGS" in src and "HF_TOKEN" not in src.split('"""')[2], k
