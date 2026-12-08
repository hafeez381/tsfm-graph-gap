"""Kaggle entry point for job J4: Graph WaveNet at 100% on PeMS-Bay (guide C17), results/gwn-L12-f100-s651-pems.

PeMS-Bay costs about 2.4 times METR-LA per epoch (1.6x sensors, 1.5x windows; METR-LA took 3.9 h), so a
full run can pass Kaggle's 12-hour limit. Training stops after the epoch that crosses 11 h, scores the best
checkpoint and writes meta.json with "stopped_by_time": true. Then attach this kernel's output as a dataset
and push again: the kernel copies the attached last.pt back and continues with --resume.
best.pt and last.pt are rewritten every epoch. Fetch with `kaggle kernels output
<user>/tgg-train-gwn-l12-f100-pems -p results/kaggle/train-gwn-l12-f100-pems`.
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-f", pyg, "-e", f"{CODE}[stgnn]"], check=True)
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

run_dir = os.path.join(results, "gwn-L12-f100-s651-pems")
prev = [p for p in glob.glob("/kaggle/input/**/gwn-L12-f100-s651-pems/last.pt", recursive=True)
        if not p.startswith(OUT)]
extra = []
if prev:
    if len(prev) != 1:
        sys.exit(f"expected at most one attached last.pt, found {prev}")
    os.makedirs(run_dir, exist_ok=True)
    for name in ("last.pt", "best.pt", "log.jsonl"):
        src = os.path.join(os.path.dirname(prev[0]), name)
        if os.path.exists(src):
            shutil.copy(src, run_dir)
    extra = ["--resume"]
    print("resuming from", prev[0], flush=True)
step("scripts.train_gwn", "--fraction", "1.0", "--mode", "full", "--ds", "pems_bay", "--data", data_dir,
     "--results", results, "--max-hours", "11", *extra)
