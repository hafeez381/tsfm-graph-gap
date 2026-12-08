"""Kaggle entry point: attention row statistics of the GAT adapters on every test window (guide C20, P3/P9).

Needs the output of the kernel tgg-adapter-matrix-bolt-l12 (the best.pt checkpoints) attached as a kernel
source: `KERNEL_SOURCES=tgg-adapter-matrix-bolt-l12 kaggle/push_kernel.sh attention-stats-bolt-l12`.
Rebuilds the bolt-L12 test cache (about 3 min on a T4), then runs scripts.attention_stats per GAT run.
Fetch with `kaggle kernels output <user>/tgg-attention-stats-bolt-l12 -p results/kaggle/attention-stats-bolt-l12`
and run `python -m scripts.failure_analysis --preds results/kaggle/attention-stats-bolt-l12/results ...`.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile

OUT, CODE = "/kaggle/working", "/tmp/code"

found = glob.glob("/kaggle/input/**/code.tgz", recursive=True)
if len(found) != 1:
    sys.exit(f"expected exactly one code.tgz under /kaggle/input, found {found}")
os.makedirs(CODE, exist_ok=True)
with tarfile.open(found[0]) as tar:
    tar.extractall(CODE, filter="data")
shutil.copy(os.path.join(os.path.dirname(found[0]), "COMMIT"), OUT)
print("commit", open(os.path.join(OUT, "COMMIT")).read().strip(), flush=True)

import torch  # noqa: E402
pyg = f"https://data.pyg.org/whl/torch-{torch.__version__.split('+')[0]}+{torch.version.cuda and 'cu' + torch.version.cuda.replace('.', '') or 'cpu'}.html"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-f", pyg, "-e", f"{CODE}[stgnn,tsfm]"], check=True)
subprocess.run(["nvidia-smi"])

env = dict(os.environ, OUT_DIR=OUT, PYTHONPATH=CODE)
data_dir = os.path.join(OUT, "data")
build_data = subprocess.run([sys.executable, "-u", "-m", "scripts.build_data", "--dataset", "metr_la",
                              "--out", data_dir], cwd=CODE, env=env)
if build_data.returncode:
    sys.exit(build_data.returncode)

ckpts = glob.glob("/kaggle/input/**/gat-bolt-L12-f100-s651/best.pt", recursive=True)
if len(ckpts) != 1:
    sys.exit(f"expected one gat-bolt-L12-f100-s651/best.pt under /kaggle/input (attach the adapter-matrix output), found {ckpts}")
ckpt_root = os.path.dirname(os.path.dirname(ckpts[0]))
cache_root = os.path.join(OUT, "cache")
build_cache = subprocess.run(
    [sys.executable, "-u", "-m", "scripts.build_cache", "--mode", "full", "--split", "test",
     "--device", "cuda", "--data", data_dir, "--out", cache_root, "--results", os.path.join(OUT, "results")],
    cwd=CODE, env=env)
if build_cache.returncode:
    sys.exit(build_cache.returncode)
for run_id in ("gat-bolt-L12-f100-s651", "gat-bolt-L12-f25-s651", "gat-bolt-L12-f5-s651"):
    r = subprocess.run([sys.executable, "-u", "-m", "scripts.attention_stats", "--mode", "full", "--run", run_id,
                        "--ckpt", ckpt_root, "--data", data_dir, "--cache-root", cache_root,
                        "--results", os.path.join(OUT, "results"), "--device", "cuda"], cwd=CODE, env=env)
    if r.returncode:
        sys.exit(r.returncode)
shutil.rmtree(cache_root)                                              # 1 GB of fp16 embeddings, rebuildable
