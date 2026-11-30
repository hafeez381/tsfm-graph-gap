"""The git commit every run's meta.json or manifest records (guide §0.7).

A Kaggle kernel extracts its code from a tarball (`git archive`, which never includes
`.git`), so `git rev-parse HEAD` fails silently there and returns an empty string. The
kernel wrapper writes the real commit to `$OUT_DIR/COMMIT` before running any script;
this reads that first, and falls back to `git rev-parse HEAD` for local development runs
where `.git` exists but `OUT_DIR`/`COMMIT` does not.
"""
import os
import subprocess


def git_sha() -> str:
    out_dir = os.environ.get("OUT_DIR")
    if out_dir:
        commit_file = os.path.join(out_dir, "COMMIT")
        if os.path.isfile(commit_file):
            sha = open(commit_file).read().strip()
            if sha:
                return sha
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
