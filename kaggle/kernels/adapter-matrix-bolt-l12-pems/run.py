"""Kaggle entry point for job J16: the GAT, MLP and full-attention adapters at 100% on the PeMS-Bay
bolt-L12 cache (guide C16), results/{gat,mlp,full}-bolt-L12-pems-f100-s651 and results/bolt-zs-L12-pems.

Rebuilds the whole cache (about 18 GB) in /tmp, like job J12 did for METR-LA, so it needs neither job J11's
nor job J4's output; J4 is needed only afterwards, to compute G. Fetch with `kaggle kernels output
<user>/tgg-adapter-matrix-bolt-l12-pems -p results/kaggle/adapter-matrix-bolt-l12-pems`.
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

env = dict(os.environ, OUT_DIR=OUT, PYTHONPATH=f"{CODE}/src:{CODE}")
data_dir, results = os.path.join(OUT, "data"), os.path.join(OUT, "results")


def step(*args):
    r = subprocess.run([sys.executable, "-u", "-m", *args], cwd=CODE, env=env)
    if r.returncode:
        sys.exit(r.returncode)


# PeMS-Bay data files and populations (guide C17, C4); tsl downloads the raw data.
step("scripts.build_data", "--dataset", "pems_bay", "--root", "/tmp/tsl_data/pems_bay", "--out", data_dir)
step("scripts.build_populations", "--ds", "pems_bay", "--data", data_dir, "--results", results)

step("scripts.build_cache", "--mode", "full", "--L", "12", "--ds", "pems_bay", "--split", "all", "--device", "cuda",
     "--data", data_dir, "--out", "/tmp/cache-pems", "--results", results)
os.rename(os.path.join(results, "bolt-zs-L12"), os.path.join(results, "bolt-zs-L12-pems"))
os.makedirs("/tmp/cache-root", exist_ok=True)
os.symlink("/tmp/cache-pems/bolt-L12", "/tmp/cache-root/bolt-L12-pems")
step("scripts.run_adapter_matrix", "--cache", "bolt-L12-pems", "--ds", "pems_bay", "--variants", "gat,mlp,full",
     "--fractions", "1.0", "--mode", "full", "--data", data_dir, "--cache-root", "/tmp/cache-root",
     "--results", results)
