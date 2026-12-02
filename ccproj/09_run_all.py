"""Step 9: run every model (each in its own process, so time and memory are per model) and
write one results table.

Usage:
    python 09_run_all.py                         # all models, seed 0
    python 09_run_all.py --seeds 0 1 2 3 4       # 5 runs, reported as mean +- std (as in HAID)
    python 09_run_all.py --only ccnn hgnn        # subset
    python 09_run_all.py --table-only            # just rebuild the table from results/
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from common import RESULTS_DIR

HERE = Path(__file__).resolve().parent
JOBS = {   # model name -> command
    "logreg": ["06_tabular_baselines.py", "--model", "logreg"],
    "lightgbm": ["06_tabular_baselines.py", "--model", "lightgbm"],
    "graphsage": ["07_graph_baselines.py", "--model", "graphsage"],
    "gat": ["07_graph_baselines.py", "--model", "gat"],
    "hgnn": ["07_graph_baselines.py", "--model", "hgnn"],
    "ccnn": ["08_ccnn.py", "--variant", "full"],
    "ccnn_no_2cells": ["08_ccnn.py", "--variant", "no2cells"],
    "ccnn_rank0_readout": ["08_ccnn.py", "--variant", "rank0"],
}
GROUP = {"logreg": "Tabular baseline", "lightgbm": "Tabular baseline", "graphsage": "Graph baseline",
         "gat": "Graph baseline", "hgnn": "Hypergraph baseline", "ccnn": "Proposed (CC)",
         "ccnn_no_2cells": "Ablation", "ccnn_rank0_readout": "Ablation"}
COLS = [("test_auroc", "AUROC"), ("test_ap_closed", "AP (closed)"), ("test_ap_merged", "AP (merged)"),
        ("test_precision_closed", "Precision (closed)"), ("test_recall_closed", "Recall (closed)"),
        ("test_f1_closed", "F1 (closed)"), ("test_f1_macro", "Macro-F1"), ("test_brier", "Brier"),
        ("test_ece", "ECE"), ("train_seconds", "Train time (s)"), ("peak_memory_mb", "Peak memory (MB)")]


def build_table():
    recs = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("*__seed*.json"))]
    if not recs:
        print("No results yet."); return
    df = pd.DataFrame(recs)
    order = [m for m in JOBS if m in set(df["model"])]
    rows = []
    for m in order:
        g = df[df["model"] == m]
        row = {"Model": m, "Type": GROUP.get(m, ""), "Runs": len(g)}
        for c, label in COLS:
            if c not in g:
                continue
            mu, sd = g[c].mean(), g[c].std(ddof=0)
            row[label] = f"{mu:.3f} ± {sd:.3f}" if len(g) > 1 and c not in ("train_seconds", "peak_memory_mb") \
                else (f"{mu:.1f}" if c in ("train_seconds", "peak_memory_mb") else f"{mu:.3f}")
        rows.append(row)
    table = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "all_runs.csv", index=False)
    table.to_csv(RESULTS_DIR / "results_table.csv", index=False)
    md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)]
    (RESULTS_DIR / "results_table.md").write_text(
        "Test-set results. Label 1 = merged, 0 = closed without merge. Threshold for "
        "precision/recall/F1 chosen on validation (max macro-F1).\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", nargs="+", choices=list(JOBS), default=None)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    if not a.table_only:
        for name in a.only or JOBS:
            for seed in a.seeds:
                cmd = [sys.executable, str(HERE / JOBS[name][0]), *JOBS[name][1:], "--seed", str(seed)]
                print(f"\n=== {name} (seed {seed}) ===", flush=True)
                r = subprocess.run(cmd)
                if r.returncode != 0:
                    print(f"!! {name} seed {seed} failed (exit {r.returncode})")
    build_table()


if __name__ == "__main__":
    main()
