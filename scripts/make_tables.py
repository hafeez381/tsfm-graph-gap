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


ZS = [("bolt-zs-L12", "Chronos-Bolt", "1 h"), ("bolt-zs-L288", "Chronos-Bolt", "1 d"),
      ("timesfm-zs-L12", "TimesFM 2.5", "1 h"), ("timesfm-zs-L288", "TimesFM 2.5", "1 d"),
      ("chronos2-zs-L12", "Chronos-2", "1 h"), ("chronos2-zs-L288", "Chronos-2", "1 d")]


def gap_table(results: str, ref: str = "gwn-L12-f100-s651") -> str:
    """Zero-shot MAE at 15/30/60 min and the 60-min gap to Graph WaveNet with its paired day-bootstrap interval."""
    st = stats.load(os.path.join(results, ref, "day_sums.npz"))
    rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
            r"Model & Lookback & 15 min & 30 min & 60 min & Gap at 60 min (95\% interval) \\", r"\midrule"]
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
        rows.append(f"Graph WaveNet, {f}\\% & 1 h & {g['mae_h3']:.2f} & {g['mae_h6']:.2f} & {g['mae_h12']:.2f} & -- \\\\")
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
