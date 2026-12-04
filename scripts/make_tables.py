"""results/*/metrics.json -> reports/<mid|final>/tables/*.tex. Deterministic: same results give byte-identical files.

Usage: python -m scripts.make_tables [--report mid] [--results results] [--ds metr_la]
"""
import argparse
import glob
import json
import os

from tgg.eval import stats

POP_NAMES = {"all": r"$P_{\text{all}}$", "onset": r"$P_{\text{onset}}$", "steady": r"$P_{\text{steady}}$",
             "graph_hi": r"$P_{\text{graph-hi}}$", "graph_lo": r"$P_{\text{graph-lo}}$"}


def runs(results: str, ds: str) -> list[tuple[str, dict]]:
    """(run id, test metrics) for every run of dataset `ds`, sorted by run id."""
    out = []
    for path in sorted(glob.glob(os.path.join(results, "*", "metrics.json"))):
        run = os.path.basename(os.path.dirname(path))
        if run.endswith(ds):
            out.append((run, json.load(open(path))))
    return out


def main_table(rs: list[tuple[str, dict]]) -> str:
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & \multicolumn{3}{c}{MAE (mph)} & \multicolumn{3}{c}{RMSE (mph)} \\",
            r"Model & 15 min & 30 min & 60 min & 15 min & 30 min & 60 min \\", r"\midrule"]
    for run, m in rs:
        p = m["populations"]["all"]
        vals = [p[f"mae_h{h}"] for h in (3, 6, 12)] + [p[f"rmse_h{h}"] for h in (3, 6, 12)]
        rows.append(run.replace("_", r"\_") + " & " + " & ".join(f"{v:.2f}" for v in vals) + r" \\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def population_table(rs: list[tuple[str, dict]]) -> str:
    pops = [p for p in POP_NAMES if all(p in m["populations"] and "mae_h12" in m["populations"][p] for _, m in rs)]
    rows = [r"\begin{tabular}{l" + "r" * len(pops) + "}", r"\toprule",
            "60-min MAE (mph) & " + " & ".join(POP_NAMES[p] for p in pops) + r" \\", r"\midrule"]
    for run, m in rs:
        rows.append(run.replace("_", r"\_") + " & " + " & ".join(f"{m['populations'][p]['mae_h12']:.2f}" for p in pops) + r" \\")
    rows.append(r"\midrule")
    rows.append("targets & " + " & ".join(f"{rs[0][1]['populations'][p]['n_targets']:,}".replace(",", "{,}") for p in pops) + r" \\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


ZS = [("bolt-zs-L12", "Chronos-Bolt", "12"), ("bolt-zs-L288", "Chronos-Bolt", "288"),
      ("timesfm-zs-L12", "TimesFM 2.5", "12"), ("timesfm-zs-L288", "TimesFM 2.5", "288"),
      ("chronos2-zs-L12", "Chronos-2", "12"), ("chronos2-zs-L288", "Chronos-2", "288")]


def gap_table(results: str, ref: str = "gwn-L12-f100-s651") -> str:
    """Zero-shot MAE at 15/30/60 min and the 60-min gap to Graph WaveNet with its paired day-bootstrap interval."""
    st = stats.load(os.path.join(results, ref, "day_sums.npz"))
    rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
            r"Model & $L$ & 15 minutes & 30 minutes & 60 minutes & Gap (95\% interval) \\", r"\midrule"]
    for run, name in (("last-value-metr_la", "Last observed value"), ("hist-avg-metr_la", "Historical average")):
        p = json.load(open(os.path.join(results, run, "metrics.json")))["populations"]["all"]
        rows.append(f"{name} & -- & {p['mae_h3']:.2f} & {p['mae_h6']:.2f} & {p['mae_h12']:.2f} & -- \\\\")
    rows.append(r"\midrule")
    for run, name, lb in ZS:
        path = os.path.join(results, run, "day_sums.npz")
        if not os.path.exists(path):
            continue
        p = json.load(open(os.path.join(results, run, "metrics.json")))["populations"]["all"]
        d, lo, hi = stats.paired_diff(stats.load(path), st, "all", 12)
        rows.append(f"{name} & {lb} & {p['mae_h3']:.2f} & {p['mae_h6']:.2f} & {p['mae_h12']:.2f} & "
                    f"{d:.2f} [{lo:.2f}, {hi:.2f}] \\\\")
    rows.append(r"\midrule")
    for f in (100, 25, 5):
        run = f"gwn-L12-f{f}-s651"
        if not os.path.exists(os.path.join(results, run, "metrics.json")):
            continue
        g = json.load(open(os.path.join(results, run, "metrics.json")))["populations"]["all"]
        rows.append(f"Graph WaveNet, {f}\\% & 12 & {g['mae_h3']:.2f} & {g['mae_h6']:.2f} & {g['mae_h12']:.2f} & -- \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def _m(results, run):
    return json.load(open(os.path.join(results, run, "metrics.json")))["populations"]


def baseline_table(results: str) -> str:
    """Naive floors and Graph WaveNet at each training fraction: test MAE at 15/30/60 min."""
    rows_in = [("last-value-metr_la", "Last observed value", "--"), ("hist-avg-metr_la", "Historical average", "--"),
               ("gwn-L12-f100-s651", "Graph WaveNet", "100\\%"), ("gwn-L12-f25-s651", "Graph WaveNet", "25\\%"),
               ("gwn-L12-f5-s651", "Graph WaveNet", "5\\%")]
    rows = [r"\begin{tabular}{llrrr}", r"\toprule", r"Model & Training data & 15 min & 30 min & 60 min \\", r"\midrule"]
    for run, name, frac in rows_in:
        p = _m(results, run)["all"]
        rows.append(f"{name} & {frac} & {p['mae_h3']:.2f} & {p['mae_h6']:.2f} & {p['mae_h12']:.2f} \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def adapter_table(results: str, matrix: str = "adapter-matrix-bolt-L12") -> str:
    """60-min test MAE per population for the last-value floor, zero-shot Bolt, the three adapters and Graph WaveNet 5%,
    with G against Graph WaveNet trained on the same fraction."""
    pops = ["all", "onset", "steady", "graph_hi", "graph_lo"]
    def only_all(path):
        d = stats.load(path); i = d["populations"].index("all")
        return {"days": d["days"], "populations": ["all"], "abs": d["abs"][i:i+1], "sq": d["sq"][i:i+1], "cnt": d["cnt"][i:i+1]}
    zs = only_all(os.path.join(results, matrix, "bolt-zs-L12", "day_sums.npz"))
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Model & Training data & All & Onset & Steady & Graph-hi & Graph-lo & $G$ (95\% interval) \\", r"\midrule"]
    spec = [("last-value-metr_la", "Last observed value", None), (f"{matrix}/bolt-zs-L12", "Zero-shot Chronos-Bolt", None),
            (f"{matrix}/mlp-bolt-L12-f100-s651", "MLP adapter", 100), (f"{matrix}/gat-bolt-L12-f100-s651", "GAT adapter", 100),
            (f"{matrix}/full-bolt-L12-f100-s651", "Full-attention adapter", 100), (f"{matrix}/gat-bolt-L12-f5-s651", "GAT adapter", 5),
            ("gwn-L12-f5-s651", "Graph WaveNet", 5)]
    for run, name, frac in spec:
        m = _m(results, run)
        cells = " & ".join(f"{m[p]['mae_h12']:.2f}" for p in pops)
        g = "--"
        if frac and "adapter" in name:
            st = only_all(os.path.join(results, f"gwn-L12-f{frac}-s651", "day_sums.npz"))
            r = stats.gap_closure(zs, only_all(os.path.join(results, run, "day_sums.npz")), st, "all", 12)
            g = f"{r['G']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
        frac_cell = f"{frac}" + r"\%" if frac else "--"
        rows.append(f"{name} & {frac_cell} & {cells} & {g} \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def data_table(data: str = "data", ds: str = "metr_la") -> str:
    """Dataset facts behind the Data paragraph, recomputed from the built arrays."""
    import numpy as np
    st = json.load(open(os.path.join(data, f"{ds}_stats.json")))
    M = np.load(os.path.join(data, f"{ds}.npz"))["M"].astype(bool)
    t = np.load(os.path.join(data, f"{ds}_windows.npz"))["test_t"]
    lb = np.stack([M[t - 11 + k] for k in range(12)]).any(0)            # (n_test, N): any observed lookback step
    tg = np.stack([M[t + 1 + k] for k in range(12)]).sum(0)             # observed targets per sensor window
    pct = lambda v: f"{100 * v:.2f}" + r"\%"
    rows = [("Sensors $N$ and five-minute steps $T$", f"{st['N']} and {st['T']:,}".replace(",", "{,}")),
            ("Period", "1 March to 27 June 2012"),
            ("Missing readings", pct(st["zero_share"])),
            ("Steps with every sensor missing", pct((~M.any(1)).mean())),
            ("Directed edges, excluding self-loops", f"{st['edges_offdiag']:,}".replace(",", "{,}")),
            (r"Size of $\mathcal{N}(i)+i$, median (minimum, maximum)", f"{st['nbr_size_median']:.0f} ({st['nbr_size_min']}, {st['nbr_size_max']})"),
            ("Sensors with no neighbour", str(len(st["isolated_sensors"]))),
            ("Training, validation and test days", ", ".join(f"{st['split_days'][k]}" for k in ("train", "val", "test"))),
            ("Training, validation and test windows", ", ".join(f"{st['split_windows'][k]:,}".replace(",", "{,}") for k in ("train", "val", "test"))),
            ("Training windows at 5\\% and 25\\%", f"{st['fraction_windows']['0.05']:,} and {st['fraction_windows']['0.25']:,}".replace(",", "{,}")),
            ("Test sensor windows with no observed lookback", pct((~lb).mean())),
            ("Observed test targets in those windows", pct(tg[~lb].sum() / tg.sum()))]
    out = [r"\begin{tabular}{lr}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
    out += [f"{a} & {b} \\\\" for a, b in rows]
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", ""])


def rmse_table(results: str) -> str:
    """Test RMSE at 15/30/60 min for every model of the gap table."""
    spec = [("last-value-metr_la", "Last observed value", "--"), ("hist-avg-metr_la", "Historical average", "--")]
    spec += [(r, n, lb) for r, n, lb in ZS] + [(f"gwn-L12-f{f}-s651", f"Graph WaveNet, {f}\\%", "12") for f in (100, 25, 5)]
    rows = [r"\begin{tabular}{llrrr}", r"\toprule", r"Model & $L$ & 15 minutes & 30 minutes & 60 minutes \\", r"\midrule"]
    for run, name, lb in spec:
        p = _m(results, run)["all"]
        rows.append(f"{name} & {lb} & {p['rmse_h3']:.2f} & {p['rmse_h6']:.2f} & {p['rmse_h12']:.2f} \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def matrix_table(results: str, matrix: str = "adapter-matrix-bolt-L12") -> str:
    """60-min test MAE per population and G for all three adapters at every training fraction."""
    pops = ["all", "onset", "steady", "graph_hi", "graph_lo"]
    def only_all(path):
        d = stats.load(path); i = d["populations"].index("all")
        return {"days": d["days"], "populations": ["all"], "abs": d["abs"][i:i+1], "sq": d["sq"][i:i+1], "cnt": d["cnt"][i:i+1]}
    zs = only_all(os.path.join(results, matrix, "bolt-zs-L12", "day_sums.npz"))
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Adapter & Training data & All & Onset & Steady & Graph-hi & Graph-lo & $G$ (95\% interval) \\", r"\midrule"]
    for k, (v, name) in enumerate((("mlp", "MLP"), ("gat", "GAT"), ("full", "Full attention"))):
        if k:
            rows.append(r"\midrule")
        for f in (100, 25, 5):
            run = f"{matrix}/{v}-bolt-L12-f{f}-s651"
            m = _m(results, run)
            r = stats.gap_closure(zs, only_all(os.path.join(results, run, "day_sums.npz")),
                                  only_all(os.path.join(results, f"gwn-L12-f{f}-s651", "day_sums.npz")), "all", 12)
            rows.append(f"{name} & {f}\\% & " + " & ".join(f"{m[p]['mae_h12']:.2f}" for p in pops)
                        + f" & {r['G']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def probe_table(results: str) -> str:
    """Validation R^2 of ridge probes on the pooled embedding: last-hour speed change against speed level."""
    r2 = json.load(open(os.path.join(results, "probe", "r2.json")))
    names = {"bolt-L12": ("Chronos-Bolt", "12", "Mean"), "bolt-L288-mean": ("Chronos-Bolt", "288", "Mean"),
             "bolt-L288-h_last": ("Chronos-Bolt", "288", "Last token"), "timesfm-L12": ("TimesFM 2.5", "12", "Last token")}
    rows = [r"\begin{tabular}{lllrr}", r"\toprule", r"Encoder & $L$ & Pooling & Speed change $R^2$ & Speed level $R^2$ \\", r"\midrule"]
    for k, (e, lb, pool) in names.items():
        rows.append(f"{e} & {lb} & {pool} & {r2[k]['trend_r2']:.3f} & {r2[k]['level_r2']:.3f} \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def pairs_table(results: str, matrix: str = "adapter-matrix-bolt-L12") -> str:
    """Every paired 60-min test MAE difference the mid report quotes, with 95% paired day-bootstrap intervals."""
    ld = lambda run: stats.load(os.path.join(results, run, "day_sums.npz"))
    zs, g5 = ld(f"{matrix}/bolt-zs-L12"), ld("gwn-L12-f5-s651")
    mlp, gat, full = (ld(f"{matrix}/{v}-bolt-L12-f100-s651") for v in ("mlp", "gat", "full"))
    num = lambda x: f"{x:.2f}".replace("-0.00", "0.00").replace("-", "$-$")
    cell = lambda t: f"{num(t[0])} [{num(t[1])}, {num(t[2])}]"
    rows = [r"\begin{tabular}{lrrr}", r"\toprule",
            r"Population & Zero-shot minus Graph WaveNet & GAT minus MLP & Full attention minus MLP \\", r"\midrule"]
    for pop, name in (("all", "All"), ("onset", "Onset"), ("steady", "Steady"), ("graph_hi", "Graph-hi"), ("graph_lo", "Graph-lo")):
        rows.append(f"{name} & {cell(stats.paired_diff(zs, g5, pop, 12))} & {cell(stats.paired_diff(gat, mlp, pop, 12))} & "
                    f"{cell(stats.paired_diff(full, mlp, pop, 12))} \\\\")
    rows.append(r"\midrule")
    rows.append(f"Onset minus steady & {cell(stats.diff_of_diffs(zs, g5, 'onset', 'steady'))} & "
                f"{cell(stats.diff_of_diffs(gat, mlp, 'onset', 'steady'))} & {cell(stats.diff_of_diffs(full, mlp, 'onset', 'steady'))} \\\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""])


def run(report: str, results: str, ds: str) -> list[str]:
    rs = runs(results, ds)
    if not rs:
        raise SystemExit(f"no results for {ds} under {results}")
    out = os.path.join("reports", report, "tables")
    os.makedirs(out, exist_ok=True)
    written = []
    tables = [(f"main_{ds}.tex", main_table(rs)), (f"populations_{ds}.tex", population_table(rs))]
    if ds == "metr_la" and os.path.exists(os.path.join(results, "gwn-L12-f100-s651", "day_sums.npz")):
        tables.append(("zeroshot_gap_metr_la.tex", gap_table(results)))
    if ds == "metr_la" and os.path.exists(os.path.join(results, "gwn-L12-f5-s651", "metrics.json")):
        tables.append(("baselines_metr_la.tex", baseline_table(results)))
    if ds == "metr_la" and os.path.exists(os.path.join(results, "adapter-matrix-bolt-L12")):
        tables.append(("adapters_metr_la.tex", adapter_table(results)))
        tables += [("app_data_metr_la.tex", data_table()), ("app_rmse_metr_la.tex", rmse_table(results)),
                   ("app_matrix_metr_la.tex", matrix_table(results)), ("app_probe_metr_la.tex", probe_table(results)),
                   ("app_pairs_metr_la.tex", pairs_table(results))]
    for name, text in tables:
        with open(os.path.join(out, name), "w") as f:
            f.write(text)
        written.append(os.path.join(out, name))
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="mid", choices=["mid", "final"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--ds", default="metr_la")
    print("\n".join(run(**vars(ap.parse_args()))))
