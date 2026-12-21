"""Run several (variant, fraction) adapter training runs on one cache in one process (guide C16).

Usage: python -m scripts.run_adapter_matrix --cache bolt-L12 --fractions 1.0,0.25,0.05 \
           --variants gat,mlp,full --mode full
"""
import argparse
import json
import os

from scripts.train_adapter import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, dest="cache_name")
    ap.add_argument("--variants", default="gat,mlp,full")
    ap.add_argument("--fractions", default="1.0")
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache-root", default="cache", dest="cache_root")
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=651)
    ap.add_argument("--calendar", action="store_true", help="guide C24 P1: time-of-day + historical-average input")
    ap.add_argument("--cal-parts", default="all", choices=["all", "tod", "ha"], dest="cal_parts",
                    help="guide §0.9 P15: which calendar features to include when --calendar is set")
    ap.add_argument("--layers", type=int, default=1, choices=[1, 2], help="2 = guide Ablation 1")
    ap.add_argument("--hf-repo", default=None, help="push each run's best.pt and log.jsonl here (tgg.ckpt.push)")
    a = ap.parse_args()

    out = []
    for variant in a.variants.split(","):
        for fraction in (float(x) for x in a.fractions.split(",")):
            print(f"=== {a.cache_name} {variant} f{fraction} ===", flush=True)
            res = run(cache_name=a.cache_name, variant=variant, fraction=fraction, mode=a.mode, ds=a.ds,
                      data=a.data, cache_root=a.cache_root, results=a.results, seed=a.seed,
                      calendar=a.calendar, cal_parts=a.cal_parts, layers=a.layers)
            print(json.dumps(res, default=str), flush=True)
            if a.hf_repo:                                        # off-VM copy, sha256-verified, after every run
                from tgg.ckpt import push
                for name in ("best.pt", "log.jsonl", "meta.json"):
                    sha = push(os.path.join(a.results, res["run_id"], name), a.hf_repo, f"{res['run_id']}/{name}")
                    print(f"pushed {res['run_id']}/{name} sha256 {sha}", flush=True)
            out.append(res["run_id"])
    print("done:", out, flush=True)
