"""Build final-report figures for RQ3 and RQ4 from saved result files.

Reads results/ (main @ def0b3d) and writes:
  - reports/final/figures/rq34_learning_curves.pdf
  - reports/final/figures/rq34_robustness.pdf

Usage:
  PYTHONPATH=src:. python -m scripts.make_final_rq34 [--results results] [--out reports/final/figures]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tgg.eval import stats  # noqa: E402

STYLE = {
    "font.size": 8,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.6,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}


def _mae60(path: Path, pop: str = "all") -> float:
    m = json.loads((path / "metrics.json").read_text())
    return float(m["populations"][pop]["mae_h12"])


def _mae60_ci(path: Path, pop: str = "all") -> tuple[float, float, float]:
    d = stats.load(str(path / "day_sums.npz"))
    w = stats._draws(len(d["days"]), stats.N_BOOT, stats.SEED)
    mean, draws = stats._mae_draws(d, pop, 12, w)
    lo, hi = stats._interval(draws)
    return float(mean), float(lo), float(hi)


def build_rq3_figure(results: Path, out: Path, preview: Path | None = None) -> Path:
    """Single-column 60-min test MAE vs training fraction on METR-LA (P_all)."""
    plt.rcParams.update(STYLE)
    fracs = [5, 25, 100]
    x = np.arange(len(fracs))

    series = [
        ("Graph WaveNet", [results / f"gwn-L12-f{f}-s651" for f in fracs], "#1f77b4", "o", "-"),
        (
            "Calendar MLP",
            [
                results / "final-extras/mlp-cal-bolt-L12-f5-s651",
                results / "final-extras/mlp-cal-bolt-L12-f25-s651",
                results / "adapter-extra/mlp-cal-bolt-L12-f100-s651",
            ],
            "#d62728",
            "s",
            "-",
        ),
        ("PatchTST", [results / f"patchtst-L12-f{f}-s651" for f in fracs], "#2ca02c", "^", "-"),
        ("Full fine-tuning", [results / f"ft-bolt-L12-f{f}-s651" for f in fracs], "#9467bd", "D", "--"),
        (
            "GAT adapter",
            [results / f"adapter-matrix-bolt-L12/gat-bolt-L12-f{f}-s651" for f in fracs],
            "#ff7f0e",
            "v",
            "-",
        ),
    ]

    zs_mae = _mae60(results / "adapter-matrix-bolt-L12/bolt-zs-L12")
    ha_mae = _mae60(results / "hist-avg-metr_la")

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.axhline(zs_mae, color="0.45", ls=":", lw=0.9, label="Zero-shot Bolt")
    ax.axhline(ha_mae, color="0.25", ls="-.", lw=0.8, label="Historical average")

    for label, paths, color, marker, ls in series:
        ys = [_mae60(p) for p in paths]
        if label == "Calendar MLP":
            # Plot 25% -> 100% solid, 5% -> 25% dashed to mark collapse to zero-shot
            ax.plot(x[1:], ys[1:], color=color, marker=marker, ms=4.2, lw=1.3, ls="-", label=label)
            ax.plot(x[:2], ys[:2], color=color, lw=1.0, ls=":")
            ax.plot(x[0], ys[0], color=color, marker=marker, ms=4.5, mfc="white", mew=1.1)
        else:
            ax.plot(x, ys, color=color, marker=marker, ms=4.0, lw=1.25, ls=ls, label=label)

    ax.set_xticks(x, ["5%\n(4.1 days)", "25%\n(20.6 days)", "100%\n(82.3 days)"])
    ax.set_xlabel("Training data fraction")
    ax.set_ylabel("60-min test MAE (mph)")
    ax.set_ylim(3.35, 6.20)
    ax.set_xlim(-0.18, 2.18)
    ax.grid(axis="y", color="0.88", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.29),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.8,
        handletextpad=0.4,
    )

    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / "rq34_learning_curves.pdf"
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    if preview is not None:
        fig.savefig(preview / "rq34_learning_curves.png", dpi=200)
    plt.close(fig)
    return pdf_path


def build_rq4_figure(results: Path, out: Path, preview: Path | None = None) -> Path:
    """Two-panel single-column figure: (a) sensor dropout, (b) edge removal."""
    plt.rcParams.update(STYLE)
    rq4 = json.loads((results / "rq4/summary.json").read_text())

    gwn0 = _mae60(results / "gwn-L12-f100-s651")
    gat0 = _mae60(results / "adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651")
    mlp0 = _mae60(results / "adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651")

    def _mean_mae(setting: str, model: str) -> float:
        draws = rq4["settings"][setting]["draws"]
        return float(np.mean([dr[model]["mae"]["mae_h12"] for dr in draws]))

    drop_x = [0, 10, 25, 50]
    drop_gwn = [gwn0, _mean_mae("drop10", "gwn"), _mean_mae("drop25", "gwn"), _mean_mae("drop50", "gwn")]
    drop_gat = [gat0, _mean_mae("drop10", "gat"), _mean_mae("drop25", "gat"), _mean_mae("drop50", "gat")]
    drop_mlp = [mlp0, _mean_mae("drop10", "mlp"), _mean_mae("drop25", "mlp"), _mean_mae("drop50", "mlp")]

    edge_x = [0, 25, 50]
    edge_gwn = [gwn0, _mean_mae("edge25", "gwn"), _mean_mae("edge50", "gwn")]
    edge_gat = [gat0, _mean_mae("edge25", "gat"), _mean_mae("edge50", "gat")]
    edge_mlp = [mlp0, _mean_mae("edge25", "mlp"), _mean_mae("edge50", "mlp")]

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05), sharey=True)

    for ax, xs, gwn_y, gat_y, mlp_y, xlabel, tag in [
        (axes[0], drop_x, drop_gwn, drop_gat, drop_mlp, "Sensors dropped (%)", "(a)"),
        (axes[1], edge_x, edge_gwn, edge_gat, edge_mlp, "Edges removed (%)", "(b)"),
    ]:
        ax.plot(xs, gwn_y, color="#1f77b4", marker="o", ms=3.8, lw=1.25, label="Graph WaveNet")
        ax.plot(xs, gat_y, color="#ff7f0e", marker="v", ms=3.8, lw=1.25, label="GAT adapter")
        ax.plot(xs, mlp_y, color="0.45", marker="s", ms=3.2, lw=1.0, ls="--", label="MLP adapter")
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
        ax.set_xlim(-4, 54)
        ax.set_ylim(3.35, 5.85)
        ax.grid(axis="y", color="0.88", lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.02, 1.03, tag, transform=ax.transAxes, va="bottom", fontsize=8)

    axes[0].set_ylabel("60-min test MAE (mph)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.13),
        ncol=3,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.5,
        handletextpad=0.35,
    )
    fig.tight_layout(w_pad=0.8)

    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / "rq34_robustness.pdf"
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    if preview is not None:
        fig.savefig(preview / "rq34_robustness.png", dpi=200)
    plt.close(fig)
    return pdf_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reports/final/figures")
    ap.add_argument("--preview", default=None)
    args = ap.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    preview = Path(args.preview) if args.preview else None
    if preview is not None:
        preview.mkdir(parents=True, exist_ok=True)
    p1 = build_rq3_figure(results, out, preview)
    p2 = build_rq4_figure(results, out, preview)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
