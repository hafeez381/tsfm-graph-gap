"""Kaggle entry point for P14 control (brief-final.md): Chronos-2 zero-shot on METR-LA test, L=12,
univariate target per sensor with NO covariates -> chronos2-uni-L12 (same code path as the covariate runs).

Fetch with:
  kaggle kernels output <user>/tgg-final-extras-chronos2-uni -p results/kaggle/final-extras-chronos2-uni --file-pattern "^(COMMIT|results/)"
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
data_dir = os.path.join(OUT, "data")
results_root = os.path.join(OUT, "results")
results_dir = os.path.join(results_root, "final-extras")


def step(*args):
    r = subprocess.run([sys.executable, "-u", "-m", *args], cwd=CODE, env=env)
    if r.returncode:
        sys.exit(r.returncode)


step("scripts.build_data", "--dataset", "metr_la", "--out", data_dir)
step("scripts.build_populations", "--ds", "metr_la", "--data", data_dir, "--results", results_root)
step("scripts.run_chronos2_cov", "--ds", "metr_la", "--L", "12", "--runs", "uni",
     "--data", data_dir, "--results", results_dir, "--device", "cuda")
