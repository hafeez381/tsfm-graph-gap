import numpy as np
import pytest
import torch

from tgg.tsfm import chronos2


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))


class _FakePipeline:
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self):
        self.model = _FakeModel()

    def predict(self, batch, prediction_length=12):
        n, N, _ = batch.shape
        preds = []
        for i in range(n):
            p = torch.zeros(N, len(self.quantiles), prediction_length)
            p[:, 4, :] = batch[i, :, -1:].expand(N, prediction_length)   # median = last lookback value
            preds.append(p)
        return preds


def test_run_picks_median_quantile_and_preserves_window_order():
    pipeline = _FakePipeline()
    rng = np.random.default_rng(0)
    windows = rng.normal(60, 5, size=(5, 3, 12)).astype(np.float32)      # 5 windows, 3 sensors, L=12
    out = chronos2.run(pipeline, windows, batch_size=2)                  # forces multiple predict() calls
    assert out.shape == (5, 3, 12)
    expected = np.repeat(windows[:, :, -1:], 12, axis=-1)
    assert np.allclose(out, expected)


def test_assert_frozen():
    pipeline = _FakePipeline()
    with pytest.raises(AssertionError):
        chronos2.assert_frozen(pipeline)
    for p in pipeline.model.parameters():
        p.requires_grad = False
    chronos2.assert_frozen(pipeline)


class _FakeCovPipeline:
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self):
        self.seen_schemas = []

    def predict(self, inputs, prediction_length=12, batch_size=256):
        if isinstance(inputs, torch.Tensor):
            n, N, _ = inputs.shape
            return [torch.full((N, len(self.quantiles), prediction_length), float(inputs[i, 0, -1]))
                    for i in range(n)]
        preds = []
        for item in inputs:
            assert item["target"].ndim == 1
            self.seen_schemas.append((tuple(sorted(item["past_covariates"])),
                                      tuple(sorted(item["future_covariates"]))))
            p = torch.zeros(1, len(self.quantiles), prediction_length)
            val = float(item["future_covariates"].get("ha", item["future_covariates"]["tod_sin"])[0])
            p[0, 4, :] = val
            preds.append(p)
        return preds


def test_p14_covariate_inputs_dataset_and_run_with_covariates(tmp_path):
    import subprocess
    import sys
    from scripts.run_chronos2_cov import run_cov
    from tgg.baselines.naive import historical_average
    from tgg.data import windows as win_mod

    T, N, L, H = 600, 4, 12, 12
    rng = np.random.default_rng(14)
    steps = np.arange(T)
    X = (60 + 5 * np.sin(2 * np.pi * steps / 288)[:, None] + rng.normal(0, 1, (T, N))).astype(np.float32)
    M = np.ones((T, N), dtype=np.uint8)
    ts = (1_330_000_000 + 300 * steps).astype(np.int64)
    w = win_mod.make(T, L_long=288, H=H)
    train_end = int(w["train_end"])
    test_t = w["test_t"][:5]

    ha_clean = historical_average(X, M, ts, train_end)
    X_future_corrupt = X.copy()
    X_future_corrupt[train_end:] += 50.0
    assert np.array_equal(ha_clean, historical_average(X_future_corrupt, M, ts, train_end))

    win_arr = np.repeat(X[test_t][:, :, None], L, axis=2).astype(np.float32)
    win_arr[0, 0, :] = np.nan                                          # all-NaN lookback must be accepted

    for ha_tbl, expected_keys in ((None, ("tod_cos", "tod_sin")), (ha_clean, ("ha", "tod_cos", "tod_sin"))):
        items = chronos2.build_covariate_inputs(win_arr, ts, test_t, ha_table=ha_tbl)
        assert len(items) == len(test_t) * N
        assert tuple(sorted(items[0]["past_covariates"])) == expected_keys
        assert tuple(sorted(items[0]["future_covariates"])) == expected_keys
        for cov in items[0]["past_covariates"].values():
            assert cov.shape == (L,)
        for cov in items[0]["future_covariates"].values():
            assert cov.shape == (H,)
        np.testing.assert_allclose(items[0]["future_covariates"]["tod_sin"] ** 2
                                   + items[0]["future_covariates"]["tod_cos"] ** 2, 1.0, atol=1e-6)

    # Verify real Chronos2Dataset accepts our schema in a subprocess so chronos stays out of sys.modules
    check_code = "\n".join([
        "import numpy as np",
        "from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode",
        "from tgg.tsfm import chronos2",
        "w = np.full((2, 2, 12), 60.0, np.float32); w[0, 0, :] = np.nan",
        "ts = (1330000000 + 300 * np.arange(50)).astype(np.int64); t = np.array([15, 16])",
        "ha = np.full((2016, 2), 55.0, np.float32)",
        "for tbl in (None, ha):",
        "    items = chronos2.build_covariate_inputs(w, ts, t, ha_table=tbl)",
        "    ds = Chronos2Dataset(items, context_length=12, prediction_length=12, batch_size=64, output_patch_size=16, mode=DatasetMode.TEST)",
        "    b = next(iter(ds))",
        "    assert len(b['target_idx_ranges']) == 4 and all(hi - lo == 1 for lo, hi in b['target_idx_ranges'])",
    ])
    subprocess.run([sys.executable, "-c", check_code], check=True)

    # End-to-end run_cov with fake pipeline (chunk_windows=2 forces multiple chunks)
    data_dir = str(tmp_path / "data")
    res_dir = str(tmp_path / "res")
    import os
    os.makedirs(data_dir)
    w_small = {k: (v[:5] if k == "test_t" else v) for k, v in w.items()}
    np.savez(f"{data_dir}/metr_la.npz", X=X, M=M, X_filled=X, tod=np.zeros(T, np.float32), ts=ts)
    np.savez(f"{data_dir}/metr_la_windows.npz", **w_small)
    pipe = _FakeCovPipeline()
    out = run_cov(pipe, X, M, ts, train_end, test_t, L, "metr_la", data_dir, res_dir,
                  runs=("tod", "todha"), also_zs=True, batch_size=32, chunk_windows=2)
    assert set(out) == {"chronos2-zs-L12", "chronos2-cov-tod-L12", "chronos2-cov-todha-L12"}
    for rid in out:
        assert os.path.isfile(f"{res_dir}/{rid}/metrics.json")
        assert os.path.isfile(f"{res_dir}/{rid}/day_sums.npz")
        assert os.path.isfile(f"{res_dir}/{rid}/meta.json")


class _FakeUniPipeline:
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def predict(self, inputs, prediction_length=12, batch_size=256):
        preds = []
        for item in inputs:
            assert item["target"].ndim == 1
            assert "past_covariates" not in item and "future_covariates" not in item
            p = torch.zeros(1, len(self.quantiles), prediction_length)
            p[0, 4, :] = float(np.nan_to_num(item["target"][-1], nan=0.0))
            preds.append(p)
        return preds


def test_p14_univariate_control(tmp_path):
    import os
    import subprocess
    import sys
    from scripts.run_chronos2_cov import run_cov
    from tgg.data import windows as win_mod

    # Verify Chronos2Dataset accepts univariate no-cov dict items in subprocess (no chronos in sys.modules)
    check_code = "\n".join([
        "import numpy as np",
        "from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode",
        "items = [{'target': np.full(12, np.nan, np.float32)}, {'target': np.full(12, 60.0, np.float32)}]",
        "ds = Chronos2Dataset(items, context_length=12, prediction_length=12, batch_size=64, output_patch_size=16, mode=DatasetMode.TEST)",
        "b = next(iter(ds))",
        "assert b['context'].shape == (2, 12) and b['target_idx_ranges'] == [(0, 1), (1, 2)]",
    ])
    subprocess.run([sys.executable, "-c", check_code], check=True)

    T, N, L, H = 600, 4, 12, 12
    rng = np.random.default_rng(15)
    X = (60 + rng.normal(0, 2, (T, N))).astype(np.float32)
    M = np.ones((T, N), dtype=np.uint8)
    ts = (1_330_000_000 + 300 * np.arange(T)).astype(np.int64)
    w = win_mod.make(T, L_long=288, H=H)
    test_t = w["test_t"][:5]
    data_dir, res_dir = str(tmp_path / "data"), str(tmp_path / "res")
    os.makedirs(data_dir)
    w_small = {k: (v[:5] if k == "test_t" else v) for k, v in w.items()}
    np.savez(f"{data_dir}/metr_la.npz", X=X, M=M, X_filled=X, tod=np.zeros(T, np.float32), ts=ts)
    np.savez(f"{data_dir}/metr_la_windows.npz", **w_small)

    out = run_cov(_FakeUniPipeline(), X, M, ts, int(w["train_end"]), test_t, L, "metr_la",
                  data_dir, res_dir, runs=("uni",), batch_size=32, chunk_windows=2)
    assert list(out) == ["chronos2-uni-L12"]
    assert out["chronos2-uni-L12"]["meta"]["covariates"] == "none"
    assert out["chronos2-uni-L12"]["meta"]["group"] == "univariate_per_sensor"
    assert os.path.isfile(f"{res_dir}/chronos2-uni-L12/metrics.json")
