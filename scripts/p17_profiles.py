"""P17 learned-neighbour profile analysis (guide §0.9 P17).

For seeds 651, 652, 653, computes per-sensor Pearson correlation of training-only observed mean weekly
speed profiles between each sensor and:
  - its top-10 learned neighbours (excluding itself),
  - its road neighbours N(i) \\ {i},
  - 10 random sensors (seed 651),
along with undirected road-graph hop distances of learned neighbours and bootstrap-over-sensors 95%
intervals for (learned - road) and (learned - random) mean correlation.

Writes results/p17/summary.json.

Usage: PYTHONPATH=src:. .venv/bin/python -m scripts.p17_profiles
"""
import argparse
import json
import os

import numpy as np

from tgg.ckpt import sha256
from tgg.eval import profiles, stats
from tgg.gitsha import git_sha

DEFAULT_SEEDS = {
    "651": "results/adapter-extra/gat-learned-bolt-L12-f100-s651/learned_adj.npz",
    "652": "results/seeds/gat-learned-bolt-L12-f100-s652/learned_adj.npz",
    "653": "results/seeds/gat-learned-bolt-L12-f100-s653/learned_adj.npz",
}


def run(
    ds: str = "metr_la",
    data: str = "data",
    out_dir: str = "results/p17",
    seed_paths: dict[str, str] | None = None,
    k_random: int = 10,
    random_seed: int = stats.SEED,
) -> dict:
    seed_paths = seed_paths or DEFAULT_SEEDS
    d = np.load(os.path.join(data, f"{ds}.npz"))
    w = np.load(os.path.join(data, f"{ds}_windows.npz"))
    g = np.load(os.path.join(data, f"{ds}_graph.npz"))
    X, M, ts = d["X"], d["M"], d["ts"]
    train_end = int(w["train_end"])
    nbr = g["nbr"].astype(bool)
    N = X.shape[1]

    prof = profiles.weekly_profiles(X, M, ts, train_end)
    corr = profiles.profile_corr_matrix(prof)
    hop_dist = profiles.road_hop_distances(nbr)

    road_mask = profiles.offdiag_mask(nbr)
    rand_mask = profiles.random_neighbours(N, k=k_random, seed=random_seed)

    road_sensor = profiles.per_sensor_means(corr, road_mask)
    rand_sensor = profiles.per_sensor_means(corr, rand_mask)
    road_all = corr[road_mask]
    rand_all = corr[rand_mask]

    isolated = np.where(~road_mask.any(axis=1))[0].tolist()

    per_seed = {}
    inputs = {}
    learned_sensor_stack = []
    for s_key, path in seed_paths.items():
        z = np.load(path)
        raw_mask = z["mask"].astype(bool)
        if raw_mask.shape != (N, N):
            raise AssertionError(f"{path}: expected mask shape {(N, N)}, got {raw_mask.shape}")
        if not np.diag(raw_mask).all():
            raise AssertionError(f"{path}: expected diagonal all True")
        l_mask = profiles.offdiag_mask(raw_mask)
        deg = l_mask.sum(axis=1)
        if not (deg == k_random).all():
            raise AssertionError(f"{path}: expected exactly {k_random} off-diagonal learned neighbours per sensor")
        inputs[f"seed_{s_key}"] = {"path": os.path.relpath(path), "sha256": sha256(path)}

        l_sensor = profiles.per_sensor_means(corr, l_mask)
        l_all = corr[l_mask]
        learned_sensor_stack.append(l_sensor)

        per_seed[s_key] = {
            "learned_per_sensor": profiles.distribution_stats(l_sensor),
            "learned_all_pairs": profiles.distribution_stats(l_all),
            "learned_minus_road": profiles.bootstrap_sensor_diff(l_sensor, road_sensor),
            "learned_minus_random": profiles.bootstrap_sensor_diff(l_sensor, rand_sensor),
            "learned_minus_random_non_isolated": profiles.bootstrap_sensor_diff(
                np.where(np.isfinite(road_sensor), l_sensor, np.nan), rand_sensor
            ),
            "road_hop_distance": profiles.hop_summary(hop_dist, l_mask),
        }

    mean_learned_sensor = np.mean(np.stack(learned_sensor_stack, axis=0), axis=0)
    summary = {
        "git_sha": git_sha(),
        "dataset": ds,
        "n_sensors": int(N),
        "n_slots": int(prof.shape[0]),
        "n_empty_profile_cells": int(np.isnan(prof).sum()),
        "train_end": train_end,
        "isolated_sensors": isolated,
        "k_neighbours": int(k_random),
        "random_seed": int(random_seed),
        "bootstrap": {"unit": "sensor", "resamples": stats.N_BOOT, "ci": stats.CI, "seed": stats.SEED},
        "inputs": inputs,
        "baselines": {
            "road_per_sensor": profiles.distribution_stats(road_sensor),
            "road_all_pairs": profiles.distribution_stats(road_all),
            "random_per_sensor": profiles.distribution_stats(rand_sensor),
            "random_all_pairs": profiles.distribution_stats(rand_all),
            "road_minus_random": profiles.bootstrap_sensor_diff(road_sensor, rand_sensor),
            "random_road_hop_distance": profiles.hop_summary(hop_dist, rand_mask),
        },
        "seeds": per_seed,
        "three_seed_sensor_average": {
            "learned_per_sensor": profiles.distribution_stats(mean_learned_sensor),
            "learned_minus_road": profiles.bootstrap_sensor_diff(mean_learned_sensor, road_sensor),
            "learned_minus_random": profiles.bootstrap_sensor_diff(mean_learned_sensor, rand_sensor),
        },
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out-dir", default="results/p17")
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
