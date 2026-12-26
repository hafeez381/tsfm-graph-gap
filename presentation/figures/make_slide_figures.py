"""Plots for the slide deck. Run from the repo root: python presentation/figures/make_slide_figures.py

Numbers with intervals are the values of reports/final/tables and appendix_rq34.tex (the report's
result tables), redrawn at slide size. The window and the weekly profile come from data/.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "presentation/figures"
sys.path.insert(0, str(ROOT / "src"))
from tgg.baselines import naive  # noqa: E402

BLUE, AMBER, GREEN, GRAY, INK = "#1D4ED8", "#B45309", "#1B7A54", "#6B7280", "#2B333B"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "axes.grid": False, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def bars(ax, x, vals, color, width, label=None):
    v = np.array(vals, float)                                   # rows of (value, low, high)
    ax.bar(x, v[:, 0], width, color=color, label=label, zorder=2,
           yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": INK})


def data_figures():
    d, w = np.load(ROOT / "data/metr_la.npz"), np.load(ROOT / "data/metr_la_windows.npz")
    X, M, te = d["X"], d["M"], int(w["train_end"])
    ha, slot = naive.historical_average(d["X"], d["M"], d["ts"], te), naive.week_slot(d["ts"])
    # Example: a fully observed onset window whose weekly profile also drops, largest drop first.
    v = np.array([np.percentile(X[:te, i][M[:te, i] == 1], 85) for i in range(X.shape[1])])
    best = (0, None, None)
    for t in w["test_t"][::3]:
        lb, fu = slice(t - 11, t + 1), slice(t + 1, t + 13)
        ok = M[lb].all(0) & M[fu].all(0) & (X[lb].min(0) > 0.9 * v) & (ha[slot[t - 11]] > 0.9 * v)
        drop = np.where(ok, np.minimum(X[t] - X[t + 12], ha[slot[t]] - ha[slot[t + 12]]) / v, 0)
        if drop.max() > best[0]:
            best = (drop.max(), t, int(drop.argmax()))
    _, t, i = best
    fig, ax = plt.subplots(figsize=(2.75, 1.45), layout="constrained")
    m = np.arange(-55, 65, 5)
    s, p = X[t - 11:t + 13, i], ha[slot[t - 11:t + 13], i]
    ax.axvspan(0, 62, color="#F3F4F6", zorder=0)
    ax.plot(m[:12], s[:12], color=BLUE, lw=1.6, marker="o", ms=2.4)
    ax.plot(m[11:], s[11:], color=INK, lw=1.2, marker="o", ms=2.4, mfc="white")
    ax.plot(m, p, color=GREEN, lw=1.2, ls="--")
    ax.set(xlim=(-58, 62), ylim=(0, 78), xticks=[-55, -30, 0, 30, 60], xlabel="Minutes from now", ylabel="Speed (mph)")
    ax.text(-56, 5, "Lookback", color=BLUE); ax.text(3, 5, "Target")
    ax.text(60, 71, "Usual speed at this hour", color=GREEN, ha="right")
    save(fig, "onset_window")
    print("window: sensor", i, "t", t, np.datetime64(int(d["ts"][t]), "s"), s.round(0), p.round(0))

    fig, ax = plt.subplots(figsize=(2.9, 1.25), layout="constrained")
    prof = np.roll(ha[:, 98], -slot[102 * 288])
    ax.plot(np.arange(2016) / 288, prof, color=GREEN, lw=0.9)
    ax.set(xticks=np.arange(7) + .5, xticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], ylim=(0, 72),
           xlim=(0, 7), ylabel="Mean speed (mph)")
    ax.tick_params(axis="x", length=0)
    for k in range(1, 7):
        ax.axvline(k, color="#DDDDDD", lw=0.6, zorder=0)
    save(fig, "weekly_profile")


def result_figures():
    # tables/rq12_app_rq1_pop.tex
    la = [(2.35, 2.01, 2.64), (8.48, 7.48, 9.35), (0.13, 0.09, 0.16), (3.20, 2.78, 3.57), (1.61, 1.34, 1.86)]
    bay = [(1.71, 1.36, 2.03), (10.68, 9.85, 11.35), (0.21, 0.18, 0.23), (2.16, 1.71, 2.55), (1.24, 0.97, 1.48)]
    fig, ax = plt.subplots(figsize=(2.8, 1.45), layout="constrained")
    x = np.arange(5)
    bars(ax, x - .2, la, BLUE, .36, "METR-LA"); bars(ax, x + .2, bay, AMBER, .36, "PeMS-Bay")
    for xi, a, b in zip(x, la, bay):
        ax.text(xi - .24, a[2] + .25, f"{a[0]:.2f}", ha="center", fontsize=6)
        ax.text(xi + .24, b[2] + .25, f"{b[0]:.2f}", ha="center", fontsize=6)
    ax.set(xticks=x, xticklabels=["All", "Onset", "Steady", "Graph-hi", "Graph-lo"], ylabel="Gap (mph)", ylim=(0, 15.5))
    ax.legend(loc="upper center", ncol=2, fontsize=6.5, handlelength=0.9, columnspacing=0.8, borderpad=0)
    save(fig, "gap_by_population")

    # tables/rq12_rq2_main.tex, G on P_all and P_onset
    names = ["MLP", "Road\nGAT", "Full\nattn.", "Learned\ngraph", "Cal.\nMLP", "Cal.\nGAT"]
    g_all = [(.22, .21, .23), (.25, .24, .26), (.26, .25, .26), (.26, .25, .27), (.86, .83, .89), (.73, .71, .75)]
    g_on = [(-.02, -.03, -.02), (.04, .03, .04), (.09, .08, .10), (.18, .16, .20), (.84, .78, .90), (.78, .73, .83)]
    fig, ax = plt.subplots(figsize=(2.45, 1.45), layout="constrained")
    x = np.arange(6)
    bars(ax, x - .2, g_all, GREEN, .36, "All windows"); bars(ax, x + .2, g_on, "#A7D3BF", .36, "Onsets")
    ax.axhline(1, color=INK, lw=0.8, ls=":"); ax.axhline(0, color=INK, lw=0.6)
    ax.text(-.45, 1.03, "Graph WaveNet", fontsize=6.5)
    ax.set(xticks=x, ylabel="Gap closure $G$", ylim=(-.08, 1.4), yticks=[0, .5, 1])
    ax.set_xticklabels(names, fontsize=6.3); ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", ncol=2, fontsize=6.5, handlelength=0.9, columnspacing=0.8, borderpad=0)
    save(fig, "gap_closure")

    # appendix_rq34.tex, tab:app-fewshot
    fig, ax = plt.subplots(figsize=(1.75, 1.45), layout="constrained")
    x = np.arange(3)
    for y, c, mk, name, at in [([5.42, 5.34, 5.36], AMBER, "v", "GAT adapter", (2, 5.47)),
                               ([4.99, 4.98, 4.98], GRAY, "s", "Fine-tuning", (2, 4.72)),
                               ([5.93, 4.32, 3.91], GREEN, "D", "Calendar MLP", (0.15, 5.86)),
                               ([4.31, 3.79, 3.59], BLUE, "o", "Graph WaveNet", (2, 3.3))]:
        ax.plot(x, y, color=c, lw=1.4, marker=mk, ms=3)
        if mk == "D":                                           # 5%: training never improved on zero-shot
            ax.plot(x[:1], y[:1], color=c, marker=mk, ms=4, mfc="white", zorder=3)
        ax.text(at[0] if at[0] < 1 else 2.1, at[1], name, ha="left" if at[0] < 1 else "right", fontsize=6.3, color=INK)
    ax.set(xticks=x, xticklabels=["5%", "25%", "100%"], xlabel="Training data", ylabel="MAE (mph)",
           xlim=(-.15, 2.15), ylim=(3.0, 6.3))
    save(fig, "learning_curves")


if __name__ == "__main__":
    data_figures()
    result_figures()
