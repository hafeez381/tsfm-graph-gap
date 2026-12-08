"""Kaggle entry point for job J11: the Chronos-Bolt L = 12 cache of the PeMS-Bay test split and the
zero-shot forecast, results/bolt-zs-L12-pems (guide C18).

The cache is written to /tmp, not to the output: job J16 rebuilds all three splits itself in about
25 minutes, so the ~18 GB cache never has to leave the VM (which is why the guide planned one kernel
per split). Fetch the output with `kaggle kernels output <user>/tgg-build-cache-bolt-l12-pems
-p results/kaggle/build-cache-bolt-l12-pems`.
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

step("scripts.build_cache", "--mode", "full", "--L", "12", "--ds", "pems_bay", "--split", "test", "--device", "cuda",
     "--data", data_dir, "--out", "/tmp/cache-pems", "--results", results)
os.rename(os.path.join(results, "bolt-zs-L12"), os.path.join(results, "bolt-zs-L12-pems"))
