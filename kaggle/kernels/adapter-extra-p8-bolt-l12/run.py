"""Kaggle entry point for job J19 (guide C24, §0.9 P8): the GAT adapter on the 2-hop and 3-hop
neighbourhoods of the symmetric road graph, 100%, L = 12, bolt-L12, seed 651. The 1-hop point is job
J12's GAT run. meta.json records the median neighbourhood size and n_sensors_not_grown. Rebuilds the cache itself, as job J12's kernel does.

Needs the Kaggle secret HF_TOKEN (a Hugging Face write token) attached to this kernel: each run's best.pt,
log.jsonl and meta.json are pushed to the private repo <hf-user>/tgg-adapter-extra with tgg.ckpt.push
(sha256-verified). Without it the kernel stops before using the GPU.

Fetch the output with `kaggle kernels output <user>/tgg-adapter-extra-p8-bolt-l12
-p results/kaggle/adapter-extra-p8-bolt-l12`; the runs are under results/adapter-extra/.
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

try:                                                       # fail fast: no off-VM copy, no run (docs/compute.md rule 4)
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    from huggingface_hub import whoami
    HF_REPO = f"{whoami()['name']}/tgg-adapter-extra"
except Exception as e:
    sys.exit(f"attach the Kaggle secret HF_TOKEN (Hugging Face write token) to this kernel: {e!r}")
print("checkpoints go to", HF_REPO, flush=True)

env = dict(os.environ, OUT_DIR=OUT, PYTHONPATH=CODE)
data_dir = os.path.join(OUT, "data")
build_data = subprocess.run([sys.executable, "-u", "-m", "scripts.build_data", "--dataset", "metr_la",
                              "--out", data_dir], cwd=CODE, env=env)
if build_data.returncode:
    sys.exit(build_data.returncode)

# Build the populations file too, so score() reports P_onset, P_steady and the graph thirds (guide C4).
populations = subprocess.run([sys.executable, "-u", "-m", "scripts.build_populations", "--ds", "metr_la",
                              "--data", data_dir, "--results", os.path.join(OUT, "results")], cwd=CODE, env=env)
if populations.returncode:
    sys.exit(populations.returncode)
cache_root = os.path.join(OUT, "cache")
build_cache = subprocess.run(
    [sys.executable, "-u", "-m", "scripts.build_cache", "--mode", "full", "--split", "all",
     "--device", "cuda", "--data", data_dir, "--out", cache_root, "--results", os.path.join(OUT, "results")],
    cwd=CODE, env=env)
if build_cache.returncode:
    sys.exit(build_cache.returncode)

results = subprocess.run(
    [sys.executable, "-u", "-m", "scripts.run_adapter_matrix", "--cache", "bolt-L12",
     "--variants", "gat-hop2,gat-hop3", "--fractions", "1.0", "--mode", "full", "--hf-repo", HF_REPO,
     "--data", data_dir, "--cache-root", cache_root, "--results", os.path.join(OUT, "results", "adapter-extra")],
    cwd=CODE, env=env)
sys.exit(results.returncode)
