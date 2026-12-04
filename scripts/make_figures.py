"""results/*/day_sums.npz -> reports/<mid|final>/figures/*.pdf.

Implemented: MAE by horizon (1-12) per model, one panel per population.
shortcut: learning curves (C23) and robustness curves (C19) are added when their run folders exist.
Usage: python -m scripts.make_figures [--report mid] [--results results] [--ds metr_la]
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tgg.eval import stats  # noqa: E402


def mae_by_horizon(results: str, ds: str, out: str) -> str:
    paths = sorted(p for p in glob.glob(os.path.join(results, "*", "day_sums.npz")) if os.path.basename(os.path.dirname(p)).endswith(ds))
    data = {os.path.basename(os.path.dirname(p)): stats.load(p) for p in paths}
    pops = [p for p in ("all", "onset", "steady") if all(p in d["populations"] for d in data.values())]
    fig, axes = plt.subplots(1, len(pops), figsize=(3.2 * len(pops), 2.6), sharey=True, squeeze=False)
    minutes = 5 * np.arange(1, 13)
    for ax, pop, tag in zip(axes[0], pops, "abc"):
        for run, d in data.items():
            k = d["populations"].index(pop)
            ax.plot(minutes, d["abs"][k].sum(0) / d["cnt"][k].sum(0), marker="o", ms=2.5, label=run)
        ax.set_title(f"({tag}) {pop}", fontsize=9)
        ax.set_xlabel("horizon (min)")
    axes[0][0].set_ylabel("MAE (mph)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=min(4, len(data)), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path = os.path.join(out, f"mae_by_horizon_{ds}.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    return path


STYLE = {"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
         "mathtext.fontset": "stix", "axes.linewidth": 0.6, "legend.fontsize": 7, "savefig.bbox": "tight"}


def _curve(path: str, pop: str = "all") -> np.ndarray:
    d = stats.load(path); k = d["populations"].index(pop)
    return d["abs"][k].sum(0) / d["cnt"][k].sum(0)                     # (12,) test MAE per horizon step


def fig_horizon(results: str, out: str) -> str:
    """(a) one-hour and (b) one-day lookback: test MAE against horizon for zero-shot TSFMs, floors and Graph WaveNet."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True)
    minutes = 5 * np.arange(1, 13)
    for ax, lb, tag in zip(axes, ("L12", "L288"), "ab"):
        runs = [(f"bolt-zs-{lb}", "Chronos-Bolt", "C0"), (f"timesfm-zs-{lb}", "TimesFM 2.5", "C1"),
                (f"chronos2-zs-{lb}", "Chronos-2", "C2"), ("last-value-metr_la", "Last observed value", "0.55"),
                ("hist-avg-metr_la", "Historical average", "0.3"), ("gwn-L12-f100-s651", "Graph WaveNet, 100%", "C3")]
        for run, name, c in runs:
            ls = "--" if c in ("0.55", "0.3") else "-"
            ax.plot(minutes, _curve(os.path.join(results, run, "day_sums.npz")), ls=ls, color=c, marker="o", ms=2, lw=1, label=name)
        ax.set_xlabel("Horizon (min)")
        ax.set_xticks([15, 30, 45, 60])
        ax.text(0.0, 1.03, f"({tag})", transform=ax.transAxes, va="bottom")
    axes[0].set_ylabel("Test MAE (mph)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    path = os.path.join(out, "app_horizon_metr_la.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def fig_adapters(results: str, out: str, matrix: str = "adapter-matrix-bolt-L12") -> str:
    """(a) validation MAE during training at 100%, (b) 60-min test MAE of GAT and full attention minus MLP per population."""
    import json
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.0))
    names = {"mlp": ("MLP", "C0"), "gat": ("GAT", "C1"), "full": ("Full attention", "C2")}
    for v, (name, c) in names.items():
        log = [json.loads(l) for l in open(os.path.join(results, matrix, f"{v}-bolt-L12-f100-s651", "log.jsonl"))]
        log = [r for r in log if "step" in r and r.get("val_mae") is not None]
        axes[0].plot([r["step"] for r in log], [r["val_mae"] for r in log], color=c, lw=1, label=name)
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("Validation MAE (mph)")
    axes[0].legend(frameon=False, loc="upper right")
    pops = [("all", "All"), ("onset", "Onset"), ("steady", "Steady"), ("graph_hi", "Graph-hi"), ("graph_lo", "Graph-lo")]
    x = np.arange(len(pops))
    load = lambda v, pop: (lambda d: {"days": d["days"], "populations": [pop], **{k: d[k][[d["populations"].index(pop)]] for k in ("abs", "sq", "cnt")}})(
        stats.load(os.path.join(results, matrix, f"{v}-bolt-L12-f100-s651", "day_sums.npz")))
    for j, v in enumerate(("gat", "full")):
        d = [stats.paired_diff(load(v, p), load("mlp", p), p, 12) for p, _ in pops]
        mid = np.array([e[0] for e in d]); err = np.array([[e[0] - e[1] for e in d], [e[2] - e[0] for e in d]])
        axes[1].errorbar(x + (j - 0.5) * 0.25, mid, yerr=err, fmt="o", ms=3, lw=1, capsize=2, color=names[v][1], label=f"{names[v][0]} minus MLP")
    axes[1].axhline(0, color="0.5", lw=0.6)
    axes[1].set_xticks(x, [n for _, n in pops])
    axes[1].set_ylabel("60-min test MAE difference (mph)")
    axes[1].legend(frameon=False, loc="center right")
    for ax, tag in zip(axes, "ab"):
        ax.text(0.0, 1.03, f"({tag})", transform=ax.transAxes, va="bottom")
    fig.tight_layout()
    path = os.path.join(out, "app_adapters_metr_la.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="mid", choices=["mid", "final"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--ds", default="metr_la")
    a = ap.parse_args()
    out = os.path.join("reports", a.report, "figures")
    os.makedirs(out, exist_ok=True)
    print(mae_by_horizon(a.results, a.ds, out))
    if a.ds == "metr_la" and a.report == "mid":
        print(fig_horizon(a.results, out))
        print(fig_adapters(a.results, out))
