"""Kaggle entry point for job J5: robustness tests (guide C19, RQ4) and the P7 blind windows, inference only.

Attach the code dataset and <user>/tgg-ckpt-j5, which holds gat/best.pt and mlp/best.pt (the 100% bolt-L12
adapters of job J12) and, if available, gwn/best.pt (Graph WaveNet 100%, job J1), plus SHA256SUMS.
Without gwn/best.pt the kernel first retrains Graph WaveNet at 100% (about 4 T4-h) and checks the 0%
setting against that run instead of the committed J1 result.

Push with `kaggle/push_kernel.sh robustness-j5 tgg-ckpt-j5`; fetch the output with
`kaggle kernels output <user>/tgg-robustness-j5 -p results/kaggle/robustness-j5`.
"""
import glob
import hashlib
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

# Checkpoints: verify every file against SHA256SUMS before use.
sums = glob.glob("/kaggle/input/**/SHA256SUMS", recursive=True)
if len(sums) != 1:
    sys.exit(f"expected exactly one SHA256SUMS (dataset tgg-ckpt-j5), found {sums}")
ckpt_root = os.path.dirname(sums[0])
for line in open(sums[0]):
    digest, name = line.split()
    path = os.path.join(ckpt_root, name)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if h != digest:
        sys.exit(f"sha256 mismatch for {name}: {h} != {digest}")
    print("verified", name, flush=True)
ckpt = {m: os.path.join(ckpt_root, m, "best.pt") for m in ("gat", "mlp", "gwn")}
for m in ("gat", "mlp"):
    if not os.path.exists(ckpt[m]):
        sys.exit(f"missing {ckpt[m]}")

import torch  # noqa: E402
pyg = f"https://data.pyg.org/whl/torch-{torch.__version__.split('+')[0]}+{torch.version.cuda and 'cu' + torch.version.cuda.replace('.', '') or 'cpu'}.html"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-f", pyg, "-e", f"{CODE}[stgnn,tsfm]"], check=True)
subprocess.run(["nvidia-smi"])

env = dict(os.environ, OUT_DIR=OUT, PYTHONPATH=f"{CODE}/src:{CODE}")
data_dir, results, cache_root = (os.path.join(OUT, x) for x in ("data", "results", "cache"))


def step(*args):
    r = subprocess.run([sys.executable, "-u", "-m", *args], cwd=CODE, env=env)
    if r.returncode:
        sys.exit(r.returncode)


step("scripts.build_data", "--dataset", "metr_la", "--out", data_dir)
step("scripts.build_populations", "--ds", "metr_la", "--data", data_dir, "--results", results)
# Only the test split of the bolt-L12 cache is needed (inference only).
step("scripts.build_cache", "--mode", "full", "--L", "12", "--split", "test", "--device", "cuda",
     "--data", data_dir, "--out", cache_root, "--results", results)

extra = []
if not os.path.exists(ckpt["gwn"]):
    print("no gwn/best.pt attached: retraining Graph WaveNet at 100% first", flush=True)
    step("scripts.train_gwn", "--fraction", "1.0", "--mode", "full", "--data", data_dir, "--results", results)
    ckpt["gwn"] = os.path.join(results, "gwn-L12-f100-s651", "best.pt")
    extra = ["--gwn-ref", os.path.join(results, "gwn-L12-f100-s651", "metrics.json")]

step("scripts.robustness", "--mode", "full", "--data", data_dir, "--cache-root", cache_root,
     "--results", results, "--gat-ckpt", ckpt["gat"], "--mlp-ckpt", ckpt["mlp"], "--gwn-ckpt", ckpt["gwn"],
     *extra)
# The cache is rebuilt on demand; do not ship it as output.
shutil.rmtree(cache_root, ignore_errors=True)
