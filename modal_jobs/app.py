"""Long GPU jobs on Modal (T4, no 12-hour session limit): J10, J4, J16, J11, J5, seeds_learned, p13, plus a GPU smoke.

Each job runs the same scripts and arguments as its Kaggle run.py. Outputs are written straight to the
Volume `tgg-runs` under /runs/<job>/ (data/ and results/), so Modal's background commits keep every epoch's
checkpoint; the Mac copy (results/modal/<job>/, gitignored) is the second off-VM copy.

    .venv/bin/python -m modal run modal_jobs/app.py::smoke            # first, a few minutes
    .venv/bin/python -m modal run --detach modal_jobs/app.py::j4      # then each job, detached
    .venv/bin/python -m modal app logs <app-id>                       # short polls
    .venv/bin/python -m modal volume get tgg-runs j4 results/modal/   # after it ends

The code shipped is `git archive HEAD` of a clean tree; its sha goes to /runs/<job>/COMMIT, which
tgg.gitsha reads through OUT_DIR, so every meta.json records it.
"""
import os
import pathlib
import subprocess
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "modal_jobs" / "_build"
RUNS = "/runs"
TORCH = "2.6.0"                                          # pyg ships torch_scatter/torch_sparse wheels for it
PYG = f"https://data.pyg.org/whl/torch-{TORCH}+cu124.html"
HOUR = 3600


def _package() -> None:
    """Refuse a dirty tree, then write the code tarball and its commit for the containers."""
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        raise SystemExit("working tree not clean: commit first, so results trace to a commit")
    BUILD.mkdir(exist_ok=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(BUILD / "code.tgz"), "HEAD"], cwd=ROOT, check=True)
    (BUILD / "COMMIT").write_text(sha + "\n")
    print("shipping commit", sha)


if modal.is_local():
    _package()

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(f"torch=={TORCH}")
    .pip_install(f"torch=={TORCH}", "torch_scatter", "torch_sparse", find_links=PYG)
    # pyproject.toml's dependencies and the stgnn, tsfm and patchtst extras; torch pinned so nothing upgrades it.
    .pip_install(f"torch=={TORCH}", "numpy>=1.26", "pandas>=2.0,<3", "scipy>=1.11", "scikit-learn>=1.3",
                 "huggingface_hub>=0.28", "matplotlib>=3.8", "torch-spatiotemporal==0.9.5",
                 "torch_geometric>=2.4", "chronos-forecasting==2.3.2", "timesfm[torch]==3.0.2",
                 "transformers>=4.40", "tables")
    .add_local_file(BUILD / "code.tgz", "/root/code.tgz")
    .add_local_file(BUILD / "COMMIT", "/root/COMMIT")
)
app = modal.App("tgg", image=image)
vol = modal.Volume.from_name("tgg-runs", create_if_missing=True)
GPU = dict(gpu="T4", cpu=2.0, memory=12288, volumes={RUNS: vol})


def _setup(job: str) -> tuple[str, dict, str]:
    """Extract the code, point OUT_DIR at /runs/<job> (holding COMMIT), return (code, env, out)."""
    import shutil
    import tarfile

    code, out = "/tmp/code", f"{RUNS}/{job}"
    os.makedirs(code, exist_ok=True)
    with tarfile.open("/root/code.tgz") as tar:
        tar.extractall(code, filter="data")
    os.makedirs(out, exist_ok=True)
    shutil.copy("/root/COMMIT", out)
    print("commit", open(f"{out}/COMMIT").read().strip(), flush=True)
    subprocess.run(["nvidia-smi"])
    return code, dict(os.environ, OUT_DIR=out, PYTHONPATH=f"{code}/src:{code}"), out


def _step(code: str, env: dict, *args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-u", "-m", *args], cwd=code, env=env, check=True)
    vol.commit()


def _data(code: str, env: dict, out: str, ds: str) -> tuple[str, str]:
    data, results = f"{out}/data", f"{out}/results"
    if not os.path.exists(f"{data}/{ds}.npz"):
        _step(code, env, "scripts.build_data", "--dataset", ds, "--root", f"/tmp/tsl_data/{ds}", "--out", data)
    _step(code, env, "scripts.build_populations", "--ds", ds, "--data", data, "--results", results)
    return data, results


def _rename_zs(results: str) -> None:
    src, dst = f"{results}/bolt-zs-L12", f"{results}/bolt-zs-L12-pems"
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists already: move it aside before rerunning")
    os.rename(src, dst)
    vol.commit()


def _verify_ckpts(ckpt_root: str) -> dict[str, str]:
    """Verify every checkpoint in ckpt_root/SHA256SUMS and return {'gat', 'mlp', 'gwn'} paths."""
    import hashlib

    sums = os.path.join(ckpt_root, "SHA256SUMS")
    if not os.path.isfile(sums):
        raise SystemExit(f"missing {sums}: upload tgg-ckpt-j5 to Volume tgg-runs at /j5-ckpts first")
    for line in open(sums):
        line = line.strip()
        if not line:
            continue
        digest, name = line.split()
        path = os.path.join(ckpt_root, name)
        if not os.path.isfile(path):
            raise SystemExit(f"missing checkpoint listed in SHA256SUMS: {path}")
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != digest:
            raise SystemExit(f"sha256 mismatch for {name}: {h} != {digest}")
        print("verified", name, h[:16], flush=True)
    ckpt = {m: os.path.join(ckpt_root, m, "best.pt") for m in ("gat", "mlp", "gwn")}
    for m, path in ckpt.items():
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}")
    return ckpt


@app.function(**GPU, timeout=HOUR // 2)
def smoke():
    """The smallest real path on a T4: CUDA, tsl, Chronos, and every job's script in --mode smoke."""
    code, env, out = _setup("smoke")
    subprocess.run([sys.executable, "-c", "import torch, tsl, chronos; assert torch.cuda.is_available(); "
                    "print(torch.__version__, torch.cuda.get_device_name(0))"], env=env, check=True)
    for args in (("scripts.train_gwn", "--fraction", "1.0", "--mode", "smoke", "--device", "cuda"),
                 ("scripts.finetune_bolt", "--fraction", "1.0", "--mode", "smoke", "--device", "cuda"),
                 ("scripts.build_cache", "--mode", "smoke", "--device", "cuda", "--out", "/tmp/smoke-cache"),
                 ("scripts.train_adapter", "--cache", "bolt-L12", "--variant", "gat", "--fraction", "1.0",
                  "--mode", "smoke", "--cache-root", "/tmp/smoke-adapter", "--device", "cuda")):
        _step(code, env, *args, "--results", f"{out}/results")
    _data(code, env, out, "pems_bay")                    # the real download, data files and populations


@app.function(**GPU, timeout=24 * HOUR)
def j10():
    """Job J10 (C15): full fine-tuning of Chronos-Bolt at 5%, 25%, 100%; a rerun skips finished fractions."""
    code, env, out = _setup("j10")
    data, results = _data(code, env, out, "metr_la")
    for fraction, pct in (("0.05", 5), ("0.25", 25), ("1.0", 100)):
        if os.path.exists(f"{results}/ft-bolt-L12-f{pct}-s651/meta.json"):
            print(f"f{pct} done, skipped", flush=True)
            continue
        _step(code, env, "scripts.finetune_bolt", "--fraction", fraction, "--mode", "full", "--device", "cuda",
              "--data", data, "--results", results)


@app.function(**GPU, timeout=24 * HOUR)
def j4():
    """Job J4 (C17): Graph WaveNet at 100% on PeMS-Bay; resumes from last.pt on the Volume if present."""
    code, env, out = _setup("j4")
    data, results = _data(code, env, out, "pems_bay")
    _step(code, env, "scripts.train_gwn", "--fraction", "1.0", "--mode", "full", "--ds", "pems_bay",
          "--device", "cuda", "--data", data, "--results", results, "--resume")


@app.function(**GPU, timeout=8 * HOUR)
def j16():
    """Job J16 (C16/C18): rebuild the PeMS-Bay bolt-L12 cache (~18 GB) on local disk, train GAT, MLP and
    full attention at 100%. Also writes the zero-shot results/bolt-zs-L12-pems."""
    code, env, out = _setup("j16")
    data, results = _data(code, env, out, "pems_bay")
    _step(code, env, "scripts.build_cache", "--mode", "full", "--L", "12", "--ds", "pems_bay", "--split", "all",
          "--device", "cuda", "--data", data, "--out", "/tmp/cache-pems", "--results", results)
    _rename_zs(results)
    os.makedirs("/tmp/cache-root", exist_ok=True)
    os.symlink("/tmp/cache-pems/bolt-L12", "/tmp/cache-root/bolt-L12-pems")
    _step(code, env, "scripts.run_adapter_matrix", "--cache", "bolt-L12-pems", "--ds", "pems_bay",
          "--variants", "gat,mlp,full", "--fractions", "1.0", "--mode", "full", "--data", data,
          "--cache-root", "/tmp/cache-root", "--results", results)


@app.function(**GPU, timeout=2 * HOUR)
def j11():
    """Job J11 (C18): the PeMS-Bay test-split cache (local disk) and zero-shot results/bolt-zs-L12-pems."""
    code, env, out = _setup("j11")
    data, results = _data(code, env, out, "pems_bay")
    _step(code, env, "scripts.build_cache", "--mode", "full", "--L", "12", "--ds", "pems_bay", "--split", "test",
          "--device", "cuda", "--data", data, "--out", "/tmp/cache-pems", "--results", results)
    _rename_zs(results)


@app.function(**GPU, timeout=4 * HOUR)
def j5(mode: str = "full"):
    """Job J5 (C19 + P7): robustness tests and blind windows, inference only (same scripts/args as Kaggle run.py).

    Checkpoints live on Volume tgg-runs under /j5-ckpts/ (with SHA256SUMS) and are sha256-verified before use.
    Pass `--mode smoke` to verify the uploaded checkpoints and run `scripts.robustness --mode smoke` on a T4.
    """
    ckpt = _verify_ckpts(f"{RUNS}/j5-ckpts")
    if mode == "smoke":
        code, env, out = _setup("smoke-j5")
        _step(code, env, "scripts.robustness", "--mode", "smoke", "--cache-root", "/tmp/smoke-robust",
              "--results", f"{out}/results", "--device", "cuda")
        return
    if mode != "full":
        raise SystemExit(f"unsupported mode {mode!r}; expected 'full' or 'smoke'")
    code, env, out = _setup("j5")
    data, results = _data(code, env, out, "metr_la")
    cache_root = "/tmp/cache-j5"
    _step(code, env, "scripts.build_cache", "--mode", "full", "--L", "12", "--split", "test", "--device", "cuda",
          "--data", data, "--out", cache_root, "--results", results)
    _step(code, env, "scripts.robustness", "--mode", "full", "--data", data, "--cache-root", cache_root,
          "--results", results, "--gat-ckpt", ckpt["gat"], "--mlp-ckpt", ckpt["mlp"], "--gwn-ckpt", ckpt["gwn"])


@app.function(**GPU, timeout=4 * HOUR)
def seeds_learned(mode: str = "full"):
    """Job S3 (extra seeds 652, 653): METR-LA bolt-L12 cache once, then gat-learned at 100% for seeds 652 and 653.

    Runs the same scripts and arguments as kaggle/kernels/adapter-extra-p5-bolt-l12/run.py plus `--seed`, writing to
    /runs/seeds-learned/results/seeds/<run>/; a rerun skips seeds whose meta.json already exists.
    Pass `--mode smoke` to run both seeds in smoke mode on a T4.
    """
    if mode == "smoke":
        code, env, out = _setup("smoke-seeds-learned")
        for seed in (652, 653):
            _step(code, env, "scripts.run_adapter_matrix", "--cache", "bolt-L12", "--variants", "gat-learned",
                  "--fractions", "1.0", "--mode", "smoke", "--cache-root", "/tmp/smoke-seeds-learned",
                  "--results", f"{out}/results/seeds", "--seed", str(seed))
        return
    if mode != "full":
        raise SystemExit(f"unsupported mode {mode!r}; expected 'full' or 'smoke'")
    code, env, out = _setup("seeds-learned")
    data, results = _data(code, env, out, "metr_la")
    cache_root = "/tmp/cache-seeds-learned"
    _step(code, env, "scripts.build_cache", "--mode", "full", "--split", "all", "--device", "cuda",
          "--data", data, "--out", cache_root, "--results", results)
    seeds_out = f"{results}/seeds"
    for seed in (652, 653):
        if os.path.exists(f"{seeds_out}/gat-learned-bolt-L12-f100-s{seed}/meta.json"):
            print(f"s{seed} done, skipped", flush=True)
            continue
        _step(code, env, "scripts.run_adapter_matrix", "--cache", "bolt-L12", "--variants", "gat-learned",
              "--fractions", "1.0", "--mode", "full", "--data", data, "--cache-root", cache_root,
              "--results", seeds_out, "--seed", str(seed))


def _write_sha256sums(run_dir: str, names: tuple[str, ...]) -> None:
    """Write SHA256SUMS for checkpoints/logs/preds in run_dir and commit to the Modal Volume."""
    import hashlib

    lines = []
    for name in names:
        path = os.path.join(run_dir, name)
        if not os.path.isfile(path):
            raise SystemExit(f"expected output missing for SHA256SUMS: {path}")
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        lines.append(f"{digest}  {name}\n")
        print("sha256", name, digest[:16], flush=True)
    with open(os.path.join(run_dir, "SHA256SUMS"), "w") as f:
        f.writelines(lines)
    vol.commit()


@app.function(**GPU, timeout=12 * HOUR)
def p13(fraction: float = 1.0, mode: str = "full"):
    """Job P13 (guide §0.9 P13): Graph WaveNet on METR-LA without the time-of-day input (`--no-tod`).

    Modelled on kaggle/kernels/train-gwn-l12-f100/run.py plus J4's `--resume` from last.pt on Volume tgg-runs and
    sha256-verified checkpoints (writes SHA256SUMS next to best.pt for verifying the local off-VM copy).
    Uses separate Volume directories `/runs/p13-f<pct>` so f100 and f25 can run in parallel without contention.
    Pass `--mode smoke` to run on a T4 in smoke mode.
    """
    pct = int(round(fraction * 100))
    run_id = f"gwn-notod-L12-f{pct}-s651"
    names = ("best.pt", "last.pt", "log.jsonl", "meta.json", "metrics.json", "day_sums.npz",
             "val_metrics.json", "val_day_sums.npz", "val_preds.npz", "test_preds.npz")
    if mode == "smoke":
        code, env, out = _setup(f"smoke-p13-f{pct}")
        results = f"{out}/results"
        _step(code, env, "scripts.train_gwn", "--fraction", str(fraction), "--mode", "smoke", "--ds", "metr_la",
              "--no-tod", "--device", "cuda", "--results", results)
        _write_sha256sums(f"{results}/{run_id}", names)
        return
    if mode != "full":
        raise SystemExit(f"unsupported mode {mode!r}; expected 'full' or 'smoke'")
    code, env, out = _setup(f"p13-f{pct}")
    data, results = _data(code, env, out, "metr_la")
    _step(code, env, "scripts.train_gwn", "--fraction", str(fraction), "--mode", "full", "--ds", "metr_la",
          "--no-tod", "--device", "cuda", "--data", data, "--results", results, "--resume")
    _write_sha256sums(f"{results}/{run_id}", names)
