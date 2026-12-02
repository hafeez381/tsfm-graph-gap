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
            r"Encoder & Lookback & 15 min & 30 min & 60 min & Gap at 60 min (95\% interval) \\", r"\midrule"]
    for run, name, lb in ZS:
        path = os.path.join(results, run, "day_sums.npz")
        if not os.path.exists(path):
            continue
        p = json.load(open(os.path.join(results, run, "metrics.json")))["populations"]["all"]
        d, lo, hi = stats.paired_diff(stats.load(path), st, "all", 12)
        rows.append(f"{name} & {lb} & {p['mae_h3']:.2f} & {p['mae_h6']:.2f} & {p['mae_h12']:.2f} & "
                    f"{d:.2f} [{lo:.2f}, {hi:.2f}] \\\\")
    g = json.load(open(os.path.join(results, ref, "metrics.json")))["populations"]["all"]
    rows += [r"\midrule", f"Graph WaveNet (trained) & 1 h & {g['mae_h3']:.2f} & {g['mae_h6']:.2f} & {g['mae_h12']:.2f} & -- \\\\"]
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
