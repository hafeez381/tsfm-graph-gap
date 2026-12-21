"""Kaggle entry point for final extras on PeMS-Bay (brief-final.md, guide §0.9 P18):
- P18: mlp-cal and gat-cal at 100% on PeMS-Bay bolt-L12 (seed 651).
Rebuilds the PeMS-Bay data, populations, and bolt-L12 cache in /tmp (as adapter-matrix-bolt-l12-pems does),
and writes results under results/final-extras/{mlp,gat}-cal-bolt-L12-pems-f100-s651/.

Fetch with:
  kaggle kernels output <user>/tgg-final-extras-bolt-l12-pems -p results/kaggle/final-extras-bolt-l12-pems --file-pattern "^(COMMIT|results/)"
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
subprocess.run(["df", "-h", "/tmp", OUT])

sys.path.insert(0, os.path.join(CODE, "src"))
from tgg.ckpt import kaggle_hf_repo  # noqa: E402

HF_REPO = kaggle_hf_repo()
HF_ARGS = ["--hf-repo", HF_REPO] if HF_REPO else []

env = dict(os.environ, OUT_DIR=OUT, PYTHONPATH=f"{CODE}/src:{CODE}")
data_dir = os.path.join(OUT, "data")
results_root = os.path.join(OUT, "results")
results_dir = os.path.join(results_root, "final-extras")


def step(*args):
    r = subprocess.run([sys.executable, "-u", "-m", *args], cwd=CODE, env=env)
    if r.returncode:
        sys.exit(r.returncode)


step("scripts.build_data", "--dataset", "pems_bay", "--root", "/tmp/tsl_data/pems_bay", "--out", data_dir)
step("scripts.build_populations", "--ds", "pems_bay", "--data", data_dir, "--results", results_root)
step("scripts.build_cache", "--mode", "full", "--L", "12", "--ds", "pems_bay", "--split", "all", "--device", "cuda",
     "--data", data_dir, "--out", "/tmp/cache-pems", "--results", results_root)
os.rename(os.path.join(results_root, "bolt-zs-L12"), os.path.join(results_root, "bolt-zs-L12-pems"))
os.makedirs("/tmp/cache-root", exist_ok=True)
os.symlink("/tmp/cache-pems/bolt-L12", "/tmp/cache-root/bolt-L12-pems")
step("scripts.run_adapter_matrix", "--cache", "bolt-L12-pems", "--ds", "pems_bay", "--variants", "mlp,gat",
     "--fractions", "1.0", "--calendar", "--mode", "full",
     "--data", data_dir, "--cache-root", "/tmp/cache-root", "--results", results_dir, *HF_ARGS)
