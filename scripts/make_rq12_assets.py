"""Generate RQ1 and RQ2 figures and LaTeX tables for the final IEEEtran report from saved results/.

Usage:
    PYTHONPATH=src:. .venv/bin/python -m scripts.make_rq12_assets \
        --results results --out ~/Developer/tsfm-graph-gap/reports/final
"""
import argparse
import json
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tgg.eval import stats

# IEEEtran conference body font is Times (serif); set globally at print size (8-9 pt).
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _load_m(root: pathlib.Path, rel: str) -> dict:
    with open(root / rel / "metrics.json") as f:
        return json.load(f)


def _load_meta(root: pathlib.Path, rel: str) -> dict:
    with open(root / rel / "meta.json") as f:
        return json.load(f)


def _load_ds(root: pathlib.Path, rel: str, only_all: bool = False) -> dict:
    d = stats.load(str(root / rel / "day_sums.npz"))
    if only_all and len(d["populations"]) > 1:
        i = d["populations"].index("all")
        return {
            "days": d["days"],
            "populations": ["all"],
            "abs": d["abs"][i : i + 1],
            "sq": d["sq"][i : i + 1],
            "cnt": d["cnt"][i : i + 1],
        }
    return d


def _mae_curve(root: pathlib.Path, rel: str, pop: str = "all") -> np.ndarray:
    d = _load_ds(root, rel)
    i = d["populations"].index(pop)
    return d["abs"][i].sum(axis=0) / d["cnt"][i].sum(axis=0)


def _fmt(v: float, dec: int = 2) -> str:
    return f"{v:.{dec}f}"


def _fmt_signed(v: float, dec: int = 2) -> str:
    if v < 0:
        return f"$-$ {abs(v):.{dec}f}".replace(" ", "")
    return f"+{v:.{dec}f}"


def _fmt_ci(v: float, lo: float, hi: float, dec: int = 2, signed: bool = False) -> str:
    fn = _fmt_signed if signed else (lambda x, d: f"$-${abs(x):.{d}f}" if x < 0 else f"{x:.{d}f}")
    return f"{fn(v, dec)} [{fn(lo, dec)}, {fn(hi, dec)}]"


def make_fig_rq1(root: pathlib.Path, fig_dir: pathlib.Path) -> None:
    """Two-panel RQ1 figure: (a) horizon curves on METR-LA, (b) 60-min gap by population on METR-LA and PeMS-Bay."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.05, 2.45), gridspec_kw={"width_ratios": [1.15, 1.0]})
    horizons = np.arange(1, 13) * 5

    series = [
        ("Chronos-Bolt ($L=12$)", "adapter-matrix-bolt-L12/bolt-zs-L12", "#1f77b4", "-", "o"),
        ("Chronos-Bolt ($L=288$)", "bolt-zs-L288", "#1f77b4", "--", "s"),
        ("TimesFM 2.5 ($L=12$)", "timesfm-zs-L12", "#ff7f0e", "-", "^"),
        ("TimesFM 2.5 ($L=288$)", "timesfm-zs-L288", "#ff7f0e", "--", "v"),
        ("Chronos-2 ($L=12$)", "final-extras/chronos2-zs-L12", "#2ca02c", "-", "D"),
        ("Chronos-2 ($L=288$)", "chronos2-zs-L288", "#2ca02c", "--", "P"),
        ("Last value", "last-value-metr_la", "#7f7f7f", ":", None),
        ("Historical avg.", "hist-avg-metr_la", "#444444", "-.", None),
        ("Graph WaveNet 100%", "gwn-L12-f100-s651", "#d62728", "-", "x"),
    ]
    for label, rel, color, ls, mk in series:
        y = _mae_curve(root, rel, "all")
        ax_a.plot(horizons, y, label=label, color=color, linestyle=ls, marker=mk,
                  markersize=2.8, linewidth=1.15, markevery=2)
    ax_a.set_xlabel("Forecast horizon (minutes)")
    ax_a.set_ylabel("Test MAE on $P_{\\mathrm{all}}$ (mph)")
    ax_a.set_xticks([5, 15, 30, 45, 60])
    ax_a.set_ylim(2.1, 6.65)
    ax_a.grid(axis="y", linestyle=":", linewidth=0.45, alpha=0.6)
    ax_a.text(-0.15, 1.04, "(a)", transform=ax_a.transAxes, fontweight="bold", fontsize=9)
    ax_a.legend(loc="upper left", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.6, fontsize=6.4)

    pops = ["all", "onset", "steady", "graph_hi", "graph_lo"]
    pop_labels = ["All", "Onset", "Steady", "Graph-hi", "Graph-lo"]
    x = np.arange(len(pops))
    w = 0.36

    m_zs = _load_ds(root, "adapter-matrix-bolt-L12/bolt-zs-L12")
    m_st = _load_ds(root, "gwn-L12-f100-s651")
    p_zs = _load_ds(root, "bolt-zs-L12-pems")
    p_st = _load_ds(root, "gwn-L12-f100-s651-pems")

    m_vals, m_err_lo, m_err_hi = [], [], []
    p_vals, p_err_lo, p_err_hi = [], [], []
    for pop in pops:
        d, lo, hi = stats.paired_diff(m_zs, m_st, pop, h=12)
        m_vals.append(d)
        m_err_lo.append(d - lo)
        m_err_hi.append(hi - d)
        d2, lo2, hi2 = stats.paired_diff(p_zs, p_st, pop, h=12)
        p_vals.append(d2)
        p_err_lo.append(d2 - lo2)
        p_err_hi.append(hi2 - d2)

    ax_b.bar(x - w / 2, m_vals, width=w, yerr=[m_err_lo, m_err_hi], capsize=2,
             color="#1f77b4", edgecolor="black", linewidth=0.5, error_kw={"lw": 0.7}, label="METR-LA")
    ax_b.bar(x + w / 2, p_vals, width=w, yerr=[p_err_lo, p_err_hi], capsize=2,
             color="#ff7f0e", edgecolor="black", linewidth=0.5, error_kw={"lw": 0.7}, label="PeMS-Bay")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(pop_labels)
    ax_b.set_ylabel("60-min zero-shot gap (mph)")
    ax_b.set_ylim(0, 12.6)
    ax_b.grid(axis="y", linestyle=":", linewidth=0.45, alpha=0.6)
    ax_b.text(-0.15, 1.04, "(b)", transform=ax_b.transAxes, fontweight="bold", fontsize=9)
    ax_b.legend(loc="upper right", frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(fig_dir / "rq12_gap_horizon_pop.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_rq2(root: pathlib.Path, fig_dir: pathlib.Path) -> None:
    """Two-panel RQ2 figure: 60-min gap closure G on (a) METR-LA and (b) PeMS-Bay for P_all and P_onset."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.05, 2.55), gridspec_kw={"width_ratios": [1.65, 1.0]}, sharey=True)

    m_zs = _load_ds(root, "adapter-matrix-bolt-L12/bolt-zs-L12")
    m_st = _load_ds(root, "gwn-L12-f100-s651")
    m_items = [
        ("MLP", "adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651"),
        ("Road\nGAT", "adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651"),
        ("Full\nAttn.", "adapter-matrix-bolt-L12/full-bolt-L12-f100-s651"),
        ("Learned\nGraph", "adapter-extra/gat-learned-bolt-L12-f100-s651"),
        ("ToD\nOnly", "final-extras/mlp-caltod-bolt-L12-f100-s651"),
        ("HA\nOnly", "final-extras/mlp-calha-bolt-L12-f100-s651"),
        ("Cal.\nMLP", "adapter-extra/mlp-cal-bolt-L12-f100-s651"),
        ("Cal.\nGAT", "adapter-extra/gat-cal-bolt-L12-f100-s651"),
        ("Cal.\nLearned", "final-extras/gat-learned-cal-bolt-L12-f100-s651"),
        ("12-wt.\nBlend", "blend-bolt-L12"),
    ]

    def _plot_panel(ax, items, zs, st, tag, show_legend=False):
        x = np.arange(len(items))
        w = 0.36
        a_v, a_lo, a_hi = [], [], []
        o_v, o_lo, o_hi = [], [], []
        for _, rel in items:
            ad = _load_ds(root, rel)
            ga = stats.gap_closure(zs, ad, st, "all", h=12)
            go = stats.gap_closure(zs, ad, st, "onset", h=12)
            a_v.append(ga["G"]); a_lo.append(ga["G"] - ga["lo"]); a_hi.append(ga["hi"] - ga["G"])
            o_v.append(go["G"]); o_lo.append(go["G"] - go["lo"]); o_hi.append(go["hi"] - go["G"])
        ax.bar(x - w / 2, a_v, width=w, yerr=[a_lo, a_hi], capsize=1.8, color="#1f77b4",
               edgecolor="black", linewidth=0.45, error_kw={"lw": 0.65}, label="$P_{\\mathrm{all}}$")
        ax.bar(x + w / 2, o_v, width=w, yerr=[o_lo, o_hi], capsize=1.8, color="#d62728",
               edgecolor="black", linewidth=0.45, error_kw={"lw": 0.65}, label="$P_{\\mathrm{onset}}$")
        ax.axhline(0.5, color="#555555", linestyle="--", linewidth=0.7)
        ax.axhline(1.0, color="#222222", linestyle=":", linewidth=0.8)
        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in items], fontsize=6.7)
        ax.grid(axis="y", linestyle=":", linewidth=0.45, alpha=0.6)
        ax.text(-0.11 if tag == "(a)" else -0.08, 1.03, tag, transform=ax.transAxes, fontweight="bold", fontsize=9)
        if show_legend:
            ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=7.2)

    _plot_panel(ax_a, m_items, m_zs, m_st, "(a)", show_legend=True)
    ax_a.set_ylabel("60-min gap closure $G$")
    ax_a.set_ylim(-0.12, 1.24)

    p_zs = _load_ds(root, "bolt-zs-L12-pems")
    p_st = _load_ds(root, "gwn-L12-f100-s651-pems")
    p_items = [
        ("MLP", "adapter-matrix-bolt-L12-pems/mlp-bolt-L12-pems-f100-s651"),
        ("Road\nGAT", "adapter-matrix-bolt-L12-pems/gat-bolt-L12-pems-f100-s651"),
        ("Full\nAttn.", "adapter-matrix-bolt-L12-pems/full-bolt-L12-pems-f100-s651"),
        ("Cal.\nMLP", "final-extras/mlp-cal-bolt-L12-pems-f100-s651"),
        ("Cal.\nGAT", "final-extras/gat-cal-bolt-L12-pems-f100-s651"),
    ]
    _plot_panel(ax_b, p_items, p_zs, p_st, "(b)", show_legend=False)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(fig_dir / "rq12_calendar_turn.pdf", bbox_inches="tight")
    plt.close(fig)


def make_tables(root: pathlib.Path, tab_dir: pathlib.Path) -> None:
    """Write all RQ1, RQ2 and Appendix RQ1/RQ2 LaTeX tabular bodies from saved results."""
    m_st = _load_ds(root, "gwn-L12-f100-s651")
    m_st_all = _load_ds(root, "gwn-L12-f100-s651", only_all=True)
    m_zs = _load_ds(root, "adapter-matrix-bolt-L12/bolt-zs-L12")

    # 1. tab:rq1-main (single-column)
    rows = [
        ("Last value", "--", "last-value-metr_la", False),
        ("Historical average", "--", "hist-avg-metr_la", False),
        ("MIDRULE", "", "", False),
        ("Chronos-Bolt", "12", "adapter-matrix-bolt-L12/bolt-zs-L12", True),
        ("Chronos-Bolt", "288", "bolt-zs-L288", True),
        ("TimesFM 2.5", "12", "timesfm-zs-L12", True),
        ("TimesFM 2.5", "288", "timesfm-zs-L288", True),
        ("Chronos-2 (grouped)", "12", "final-extras/chronos2-zs-L12", True),
        ("Chronos-2 (grouped)", "288", "chronos2-zs-L288", True),
        ("MIDRULE", "", "", False),
        ("Graph WaveNet 100\\%", "12", "gwn-L12-f100-s651", False),
    ]
    lines = [
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Model & $L$ & 15 min & 30 min & 60 min & Gap (95\% CI) \\",
        r"\midrule",
    ]
    for name, L, rel, is_zs in rows:
        if name == "MIDRULE":
            lines.append(r"\midrule")
            continue
        mp = _load_m(root, rel)["populations"]["all"]
        if is_zs:
            d, lo, hi = stats.paired_diff(_load_ds(root, rel, only_all=True), m_st_all, "all", h=12)
            gap_s = _fmt_ci(d, lo, hi)
        else:
            gap_s = "--"
        lines.append(f"{name} & {L} & {_fmt(mp['mae_h3'])} & {_fmt(mp['mae_h6'])} & {_fmt(mp['mae_h12'])} & {gap_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / "rq12_rq1_main.tex").write_text("\n".join(lines) + "\n")

    # 2. tab:rq2-main (full-width table* in RQ2)
    rq2_rows = [
        ("Zero-shot Chronos-Bolt", "adapter-matrix-bolt-L12/bolt-zs-L12", False),
        ("MIDRULE", "", False),
        ("MLP adapter", "adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651", True),
        ("GAT adapter (road)", "adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651", True),
        ("Full-attention adapter", "adapter-matrix-bolt-L12/full-bolt-L12-f100-s651", True),
        ("Learned-graph GAT", "adapter-extra/gat-learned-bolt-L12-f100-s651", True),
        ("MIDRULE", "", False),
        ("MLP, time of day only", "final-extras/mlp-caltod-bolt-L12-f100-s651", True),
        ("MLP, historical average only", "final-extras/mlp-calha-bolt-L12-f100-s651", True),
        ("Calendar MLP (both)", "adapter-extra/mlp-cal-bolt-L12-f100-s651", True),
        ("Calendar GAT (road)", "adapter-extra/gat-cal-bolt-L12-f100-s651", True),
        ("Calendar learned GAT", "final-extras/gat-learned-cal-bolt-L12-f100-s651", True),
        ("Fixed blend (12 weights)", "blend-bolt-L12", True),
        ("MIDRULE", "", False),
        ("Graph WaveNet, 100\\%", "gwn-L12-f100-s651", False),
        ("Graph WaveNet, no clock", "gwn-notod-L12-f100-s651", False),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Model (METR-LA, $L=12$, 100\%) & $P_{\text{all}}$ & $P_{\text{onset}}$ & $P_{\text{steady}}$ & $P_{\text{graph-hi}}$ & $P_{\text{graph-lo}}$ & $G$ on $P_{\text{all}}$ (95\% CI) & $G$ on $P_{\text{onset}}$ (95\% CI) \\",
        r"\midrule",
    ]
    for name, rel, has_g in rq2_rows:
        if name == "MIDRULE":
            lines.append(r"\midrule")
            continue
        m = _load_m(root, rel)["populations"]
        if has_g:
            ad = _load_ds(root, rel)
            ga = stats.gap_closure(m_zs, ad, m_st, "all", h=12)
            go = stats.gap_closure(m_zs, ad, m_st, "onset", h=12)
            ga_s, go_s = _fmt_ci(ga["G"], ga["lo"], ga["hi"]), _fmt_ci(go["G"], go["lo"], go["hi"])
        elif "bolt-zs" in rel:
            ga_s, go_s = "0", "0"
        elif rel == "gwn-L12-f100-s651":
            ga_s, go_s = "1", "1"
        else:
            ga_s, go_s = "--", "--"
        lines.append(
            f"{name} & {_fmt(m['all']['mae_h12'])} & {_fmt(m['onset']['mae_h12'])} & {_fmt(m['steady']['mae_h12'])} & "
            f"{_fmt(m['graph_hi']['mae_h12'])} & {_fmt(m['graph_lo']['mae_h12'])} & {ga_s} & {go_s} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / "rq12_rq2_main.tex").write_text("\n".join(lines) + "\n")

    # 3. tab:rq2-chronos2 (single-column in RQ2)
    c2_rows = [
        ("Grouped (all sensors)", "final-extras/chronos2-zs-L12"),
        ("Univariate alone", "final-extras/chronos2-uni-L12"),
        ("Univariate + ToD", "final-extras/chronos2-cov-tod-L12"),
        ("Univariate + ToD + HA", "final-extras/chronos2-cov-todha-L12"),
        ("Calendar MLP (trained)", "adapter-extra/mlp-cal-bolt-L12-f100-s651"),
    ]
    lines = [
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Chronos-2 ($L=12$) & All & Onset & Steady & Graph-hi & Graph-lo \\",
        r"\midrule",
    ]
    for name, rel in c2_rows:
        m = _load_m(root, rel)["populations"]
        if "Calendar" in name:
            lines.append(r"\midrule")
        lines.append(
            f"{name} & {_fmt(m['all']['mae_h12'])} & {_fmt(m['onset']['mae_h12'])} & "
            f"{_fmt(m['steady']['mae_h12'])} & {_fmt(m['graph_hi']['mae_h12'])} & {_fmt(m['graph_lo']['mae_h12'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / "rq12_rq2_chronos2.tex").write_text("\n".join(lines) + "\n")

    # 4. Appendix tab:app-rq1-pop (5-population gaps on METR-LA and PeMS-Bay)
    p_zs = _load_ds(root, "bolt-zs-L12-pems")
    p_st = _load_ds(root, "gwn-L12-f100-s651-pems")
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Population & \multicolumn{3}{c}{METR-LA (60-min MAE, mph)} & \multicolumn{3}{c}{PeMS-Bay (60-min MAE, mph)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & Bolt ZS & GWN 100\% & Gap (95\% CI) & Bolt ZS & GWN 100\% & Gap (95\% CI) \\",
        r"\midrule",
    ]
    m_z_m = _load_m(root, "adapter-matrix-bolt-L12/bolt-zs-L12")["populations"]
    m_s_m = _load_m(root, "gwn-L12-f100-s651")["populations"]
    p_z_m = _load_m(root, "bolt-zs-L12-pems")["populations"]
    p_s_m = _load_m(root, "gwn-L12-f100-s651-pems")["populations"]
    for pop, lbl in [("all", "$P_{\\text{all}}$"), ("onset", "$P_{\\text{onset}}$"),
                     ("steady", "$P_{\\text{steady}}$"), ("graph_hi", "$P_{\\text{graph-hi}}$"),
                     ("graph_lo", "$P_{\\text{graph-lo}}$")]:
        dm, lom, him = stats.paired_diff(m_zs, m_st, pop, h=12)
        dp, lop, hip = stats.paired_diff(p_zs, p_st, pop, h=12)
        lines.append(
            f"{lbl} & {_fmt(m_z_m[pop]['mae_h12'])} & {_fmt(m_s_m[pop]['mae_h12'])} & {_fmt_ci(dm, lom, him)} & "
            f"{_fmt(p_z_m[pop]['mae_h12'])} & {_fmt(p_s_m[pop]['mae_h12'])} & {_fmt_ci(dp, lop, hip)} \\\\"
        )
    dm, lom, him = stats.diff_of_diffs(m_zs, m_st, "onset", "steady", h=12)
    dp, lop, hip = stats.diff_of_diffs(p_zs, p_st, "onset", "steady", h=12)
    lines.append(r"\midrule")
    lines.append(f"Onset minus steady & -- & -- & {_fmt_ci(dm, lom, him)} & -- & -- & {_fmt_ci(dp, lop, hip)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / "rq12_app_rq1_pop.tex").write_text("\n".join(lines) + "\n")

    # 5. Appendix tab:app-rq2-seeds (3-seed paired contrasts)
    seed_pairs = [
        ("GAT minus MLP", "$P_{\\text{onset}}$", "onset",
         ["adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651", "seeds/gat-bolt-L12-f100-s652", "seeds/gat-bolt-L12-f100-s653"],
         ["adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651", "seeds/mlp-bolt-L12-f100-s652", "seeds/mlp-bolt-L12-f100-s653"]),
        ("GAT minus MLP", "$P_{\\text{steady}}$", "steady",
         ["adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651", "seeds/gat-bolt-L12-f100-s652", "seeds/gat-bolt-L12-f100-s653"],
         ["adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651", "seeds/mlp-bolt-L12-f100-s652", "seeds/mlp-bolt-L12-f100-s653"]),
        ("Cal. MLP minus MLP", "$P_{\\text{all}}$", "all",
         ["adapter-extra/mlp-cal-bolt-L12-f100-s651", "seeds/mlp-cal-bolt-L12-f100-s652", "seeds/mlp-cal-bolt-L12-f100-s653"],
         ["adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651", "seeds/mlp-bolt-L12-f100-s652", "seeds/mlp-bolt-L12-f100-s653"]),
        ("Cal. MLP minus MLP", "$P_{\\text{onset}}$", "onset",
         ["adapter-extra/mlp-cal-bolt-L12-f100-s651", "seeds/mlp-cal-bolt-L12-f100-s652", "seeds/mlp-cal-bolt-L12-f100-s653"],
         ["adapter-matrix-bolt-L12/mlp-bolt-L12-f100-s651", "seeds/mlp-bolt-L12-f100-s652", "seeds/mlp-bolt-L12-f100-s653"]),
        ("Cal. GAT minus Cal. MLP", "$P_{\\text{all}}$", "all",
         ["adapter-extra/gat-cal-bolt-L12-f100-s651", "seeds/gat-cal-bolt-L12-f100-s652", "seeds/gat-cal-bolt-L12-f100-s653"],
         ["adapter-extra/mlp-cal-bolt-L12-f100-s651", "seeds/mlp-cal-bolt-L12-f100-s652", "seeds/mlp-cal-bolt-L12-f100-s653"]),
        ("Cal. GAT minus Cal. MLP", "$P_{\\text{onset}}$", "onset",
         ["adapter-extra/gat-cal-bolt-L12-f100-s651", "seeds/gat-cal-bolt-L12-f100-s652", "seeds/gat-cal-bolt-L12-f100-s653"],
         ["adapter-extra/mlp-cal-bolt-L12-f100-s651", "seeds/mlp-cal-bolt-L12-f100-s652", "seeds/mlp-cal-bolt-L12-f100-s653"]),
        ("Learned minus road GAT", "$P_{\\text{onset}}$", "onset",
         ["adapter-extra/gat-learned-bolt-L12-f100-s651", "seeds/gat-learned-bolt-L12-f100-s652", "seeds/gat-learned-bolt-L12-f100-s653"],
         ["adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651", "seeds/gat-bolt-L12-f100-s652", "seeds/gat-bolt-L12-f100-s653"]),
    ]
    lines = [
        r"\begin{tabular}{@{}lllll@{}}",
        r"\toprule",
        r"Contrast (60-min MAE, mph) & Population & Seed 651 & Seed 652 & Seed 653 \\",
        r"\midrule",
    ]
    for lbl, plbl, pop, a_list, b_list in seed_pairs:
        cells = []
        for a, b in zip(a_list, b_list):
            d, lo, hi = stats.paired_diff(_load_ds(root, a), _load_ds(root, b), pop, h=12)
            cells.append(_fmt_ci(d, lo, hi, signed=True))
        lines.append(f"{lbl} & {plbl} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / "rq12_app_rq2_seeds.tex").write_text("\n".join(lines) + "\n")

    # 6. Appendix tab:app-rq2-variants (GAT variants, TimesFM, PeMS-Bay, L=288)
    lines = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Setting & Model & $P_{\text{all}}$ & $P_{\text{onset}}$ & $P_{\text{steady}}$ & $G$ on $P_{\text{all}}$ & $G$ on $P_{\text{onset}}$ \\",
        r"\midrule",
    ]
    gat_ref = _load_ds(root, "adapter-matrix-bolt-L12/gat-bolt-L12-f100-s651")
    for name, rel in [
        ("GATv2 (dynamic)", "adapter-extra/gatv2-bolt-L12-f100-s651"),
        ("2-hop road GAT", "adapter-extra/gat-hop2-bolt-L12-f100-s651"),
        ("3-hop road GAT", "adapter-extra/gat-hop3-bolt-L12-f100-s651"),
        ("2-layer road GAT", "adapter-extra/gat-2l-bolt-L12-f100-s651"),
    ]:
        m = _load_m(root, rel)["populations"]
        ad = _load_ds(root, rel)
        ga = stats.gap_closure(m_zs, ad, m_st, "all", h=12)
        go = stats.gap_closure(m_zs, ad, m_st, "onset", h=12)
        lines.append(
            f"METR-LA $L=12$ & {name} & {_fmt(m['all']['mae_h12'])} & {_fmt(m['onset']['mae_h12'])} & "
            f"{_fmt(m['steady']['mae_h12'])} & {_fmt_ci(ga['G'], ga['lo'], ga['hi'])} & {_fmt_ci(go['G'], go['lo'], go['hi'])} \\\\"
        )
    lines.append(r"\midrule")
    tf_zs = _load_ds(root, "adapter-matrix-timesfm-L12/timesfm-zs-L12")
    for name, rel in [
        ("MLP adapter", "adapter-matrix-timesfm-L12/mlp-timesfm-L12-f100-s651"),
        ("GAT adapter", "adapter-matrix-timesfm-L12/gat-timesfm-L12-f100-s651"),
        ("Full attention", "adapter-matrix-timesfm-L12/full-timesfm-L12-f100-s651"),
    ]:
        m = _load_m(root, rel)["populations"]
        ad = _load_ds(root, rel)
        ga = stats.gap_closure(tf_zs, ad, m_st, "all", h=12)
        go = stats.gap_closure(tf_zs, ad, m_st, "onset", h=12)
        lines.append(
            f"TimesFM $L=12$ & {name} & {_fmt(m['all']['mae_h12'])} & {_fmt(m['onset']['mae_h12'])} & "
            f"{_fmt(m['steady']['mae_h12'])} & {_fmt_ci(ga['G'], ga['lo'], ga['hi'])} & {_fmt_ci(go['G'], go['lo'], go['hi'])} \\\\"
        )
    lines.append(r"\midrule")
    for name, rel in [
        ("MLP adapter", "adapter-matrix-bolt-L12-pems/mlp-bolt-L12-pems-f100-s651"),
        ("GAT adapter", "adapter-matrix-bolt-L12-pems/gat-bolt-L12-pems-f100-s651"),
        ("Full attention", "adapter-matrix-bolt-L12-pems/full-bolt-L12-pems-f100-s651"),
        ("Calendar MLP", "final-extras/mlp-cal-bolt-L12-pems-f100-s651"),
        ("Calendar GAT", "final-extras/gat-cal-bolt-L12-pems-f100-s651"),
    ]:
        m = _load_m(root, rel)["populations"]
        ad = _load_ds(root, rel)
        ga = stats.gap_closure(p_zs, ad, p_st, "all", h=12)
        go = stats.gap_closure(p_zs, ad, p_st, "onset", h=12)
        lines.append(
            f"PeMS-Bay $L=12$ & {name} & {_fmt(m['all']['mae_h12'])} & {_fmt(m['onset']['mae_h12'])} & "
            f"{_fmt(m['steady']['mae_h12'])} & {_fmt_ci(ga['G'], ga['lo'], ga['hi'])} & {_fmt_ci(go['G'], go['lo'], go['hi'])} \\\\"
        )
    lines.append(r"\midrule")
    zs288 = _load_ds(root, "bolt-zs-L288", only_all=True)
    for name, rel in [
        ("MLP adapter", "mlp-bolt-L288-f100-s651"),
        ("GAT adapter", "gat-bolt-L288-f100-s651"),
        ("Full attention", "full-bolt-L288-f100-s651"),
    ]:
        m = _load_m(root, rel)["populations"]
        ad = _load_ds(root, rel, only_all=True)
        ga = stats.gap_closure(zs288, ad, m_st_all, "all", h=12)
        lines.append(
            f"METR-LA $L=288$ & {name} & {_fmt(m['all']['mae_h12'])} & {_fmt(m['onset']['mae_h12'])} & "
            f"{_fmt(m['steady']['mae_h12'])} & {_fmt_ci(ga['G'], ga['lo'], ga['hi'])} & -- \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / "rq12_app_rq2_variants.tex").write_text("\n".join(lines) + "\n")

    # 7. Appendix tab:app-rq2-diag (Failure analysis, P17, and P13 recomputed G)
    fail = json.load(open(root / "failure/summary.json"))
    p17 = json.load(open(root / "p17/summary.json"))
    p3 = fail["P3_attention_entropy"]
    p4 = fail["P4_self_weight_dilution"]
    p9 = fail["P9_upstream_attention"]["upstream_share"]
    p10 = fail["P10_lead_time"]["all_onsets"]
    lines = [
        r"\begin{tabular}{@{}lr@{}}",
        r"\toprule",
        r"Diagnostic quantity (METR-LA test, $L=12$) & Value \\",
        r"\midrule",
        f"Mean relative attention entropy, all / onset / steady & {p3['all']['mean']:.3f} / {p3['onset']['mean']:.3f} / {p3['steady']['mean']:.3f} \\\\",
        f"Mean self-attention weight $\\alpha_{{ii}}$ (median sensor) & {fail['self_weight']['mean']:.3f} ({fail['self_weight']['median_sensor']:.3f}) \\\\",
        f"Spearman $\\rho$, GAT$-$MLP vs.\\ level gap, steady (206 sensors) & {_fmt_ci(p4['steady_windows']['spearman_rho'], p4['steady_windows']['lo'], p4['steady_windows']['hi'])} \\\\",
        f"Upstream attention share, onset / steady & {p9['onset']:.3f} / {p9['steady']:.3f} \\\\",
        f"Upstream share difference, onset minus steady & {_fmt_ci(p9['onset_minus_steady']['diff'], p9['onset_minus_steady']['lo'], p9['onset_minus_steady']['hi'], 3, True)} \\\\",
        f"Onsets never flagged (5{{,}}473 events), Bolt / MLP / GAT / GWN & {100*p10['bolt-zs-L12']['share_never_flagged']:.1f}\\% / {100*p10['mlp-bolt-L12-f100-s651']['share_never_flagged']:.1f}\\% / {100*p10['gat-bolt-L12-f100-s651']['share_never_flagged']:.1f}\\% / {100*p10['gwn-L12-f100-s651']['share_never_flagged']:.1f}\\% \\\\",
        f"Mean warning lead on flagged onsets, GAT / GWN (min) & {p10['gat-bolt-L12-f100-s651']['mean_lead_min']:.1f} / {p10['gwn-L12-f100-s651']['mean_lead_min']:.1f} \\\\",
        r"\midrule",
        f"Profile correlation, road / learned (3-seed mean) / random & {p17['baselines']['road_per_sensor']['mean']:.3f} / {p17['three_seed_sensor_average']['learned_per_sensor']['mean']:.3f} / {p17['baselines']['random_per_sensor']['mean']:.3f} \\\\",
        f"Profile correlation, learned minus road (3-seed mean) & {_fmt_ci(p17['three_seed_sensor_average']['learned_minus_road']['diff'], p17['three_seed_sensor_average']['learned_minus_road']['lo'], p17['three_seed_sensor_average']['learned_minus_road']['hi'], 3, True)} \\\\",
        f"Mean road-hop distance, learned (s651--653) / random & {p17['seeds']['651']['road_hop_distance']['reachable_mean']:.2f}--{p17['seeds']['652']['road_hop_distance']['reachable_mean']:.2f} / {p17['baselines']['random_road_hop_distance']['reachable_mean']:.2f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (tab_dir / "rq12_app_rq2_diag.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reports/final")
    args = ap.parse_args()
    root = pathlib.Path(args.results).resolve()
    out = pathlib.Path(args.out).expanduser().resolve()
    fig_dir, tab_dir = out / "figures", out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    make_fig_rq1(root, fig_dir)
    make_fig_rq2(root, fig_dir)
    make_tables(root, tab_dir)
    print("wrote RQ1/RQ2 figures and tables to", out)


if __name__ == "__main__":
    main()
