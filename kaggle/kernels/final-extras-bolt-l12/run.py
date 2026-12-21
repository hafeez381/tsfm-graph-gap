"""Kaggle entry point for final extras on METR-LA (brief-final.md, guide §0.9 P11, P15, P16):
- P11: mlp-cal and gat-cal at f5 and f25 (historical average fitted only on the fraction block)
- P15: mlp-caltod and mlp-calha at f100
- P16: gat-learned-cal at f100
Rebuilds the bolt-L12 cache once, saves bolt-zs-L12 val_preds.npz alongside test_preds.npz (for P12),
and writes all 7 adapter runs under results/final-extras/<run>/.

Fetch with:
  kaggle kernels output <user>/tgg-final-extras-bolt-l12 -p results/kaggle/final-extras-bolt-l12 --file-pattern "^(COMMIT|results/)"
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

sys.path.insert(0, os.path.join(CODE, "src"))
from tgg.ckpt import kaggle_hf_repo  # noqa: E402
from tgg.tsfm import cache as tsfm_cache  # noqa: E402
import numpy as np  # noqa: E402

HF_REPO = kaggle_hf_repo()
HF_ARGS = ["--hf-repo", HF_REPO] if HF_REPO else []

env = dict(os.environ, OUT_DIR=OUT, PYTHONPATH=f"{CODE}/src:{CODE}")
data_dir = os.path.join(OUT, "data")
results_root = os.path.join(OUT, "results")
results_dir = os.path.join(results_root, "final-extras")
cache_root = os.path.join(OUT, "cache")


def step(*args):
    r = subprocess.run([sys.executable, "-u", "-m", *args], cwd=CODE, env=env)
    if r.returncode:
        sys.exit(r.returncode)


step("scripts.build_data", "--dataset", "metr_la", "--out", data_dir)
step("scripts.build_populations", "--ds", "metr_la", "--data", data_dir, "--results", results_root)
step("scripts.build_cache", "--mode", "full", "--L", "12", "--split", "all", "--device", "cuda",
     "--data", data_dir, "--out", cache_root, "--results", results_root)

# Also save zero-shot val predictions (t, yhat) from the val cache for P12 blend baseline
val_arr = tsfm_cache.open_memmap_dir(os.path.join(cache_root, "bolt-L12", "val"))
zs_dir = os.path.join(results_root, "bolt-zs-L12")
os.makedirs(zs_dir, exist_ok=True)
np.savez(os.path.join(zs_dir, "val_preds.npz"), t=np.asarray(val_arr["t"]), yhat=np.asarray(val_arr["y0"]))
print("saved bolt-zs-L12/val_preds.npz", flush=True)

# P11: mlp-cal and gat-cal at 5% and 25% (fraction-scoped HA)
step("scripts.run_adapter_matrix", "--cache", "bolt-L12", "--variants", "mlp,gat",
     "--fractions", "0.05,0.25", "--calendar", "--mode", "full",
     "--data", data_dir, "--cache-root", cache_root, "--results", results_dir, *HF_ARGS)

# P15: mlp-caltod and mlp-calha at 100%
for parts in ("tod", "ha"):
    step("scripts.run_adapter_matrix", "--cache", "bolt-L12", "--variants", "mlp",
         "--fractions", "1.0", "--calendar", "--cal-parts", parts, "--mode", "full",
         "--data", data_dir, "--cache-root", cache_root, "--results", results_dir, *HF_ARGS)

# P16: gat-learned-cal at 100%
step("scripts.run_adapter_matrix", "--cache", "bolt-L12", "--variants", "gat-learned",
     "--fractions", "1.0", "--calendar", "--mode", "full",
     "--data", data_dir, "--cache-root", cache_root, "--results", results_dir, *HF_ARGS)
