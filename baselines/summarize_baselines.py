"""Collect the Member 3 baseline runs into one comparison table (test split, mean ± std over seeds).

Usage (from the repo root, after running the training scripts):
  python baselines/summarize_baselines.py            # reads/writes baselines/results/
  python baselines/summarize_baselines.py path/to/results

Reads   results/tabular/metrics.csv                   (train_tabular_baselines.py, both splits)
        results/graphsage_<complex>_<flags>/           (train_graphsage_1cells.py, chronological split)
Writes  results/baseline_comparison.csv  (all metrics, mean + std columns)
        results/baseline_comparison.md   (short table that renders on GitHub)
"""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
KEYS = ["auroc", "ap_closed", "ap_merged", "macro_f1", "precision_closed", "recall_closed",
        "f1_closed", "brier", "ece"]
SPLIT = {"time": "chronological", "repo": "repository-disjoint"}
rows = []


def add(split, cohort, model, features, test_df, seconds, ram_mb):
    r = {"split": split, "cohort": cohort, "model": model, "features": features, "runs": len(test_df),
         "test_prs": int(test_df.n.iloc[0]), "test_closed_rate": round(float(test_df.closed_rate.iloc[0]), 4)}
    for k in KEYS:
        r[f"{k}_mean"] = test_df[k].mean()
        r[f"{k}_std"] = test_df[k].std(ddof=1) if len(test_df) > 1 else 0.0
    r["train_seconds_per_run"], r["peak_ram_mb"] = seconds, ram_mb
    rows.append(r)


tab = R / "tabular" / "metrics.csv"
if tab.exists():
    m = pd.read_csv(tab)
    names = {"majority": "Majority class", "logreg": "Logistic Regression",
             "logreg_balanced": "Logistic Regression (class-balanced)", "lightgbm": "LightGBM"}
    for sp in [s for s in ["time", "repo"] if s in set(m.split)]:
        for key, label in names.items():
            t = m[(m.split == sp) & (m.model == key) & (m.part == "test")]
            if len(t):
                add(SPLIT[sp], "full (87k)", label, "53 PR-level features" if key != "majority" else "none",
                    t, t.train_seconds.mean(), t.peak_ram_mb.max())

COHORT = {"entity_prs-all_seed-0": "full (87k)", "entity_prs-12000_seed-0": "12k sample"}
for cohort, clabel in COHORT.items():
    for tag, label, feats in [
        ("L2_h64_meanmax_x2-all_cw-none", "GraphSAGE (2 layers), 2-cells-branch complex", "0/1-cell graph + PR features"),
        ("L0_h64_meanmax_x2-all_cw-none", "GraphSAGE, no message passing", "pooled 0-cell features + PR features"),
        ("L2_h64_meanmax_x2-none_cw-none", "GraphSAGE, graph only", "0/1-cell graph, no PR-level features")]:
        d = R / f"graphsage_{cohort}_{tag}"
        if not d.exists():
            continue
        m, js = pd.read_csv(d / "metrics.csv"), json.loads((d / "results.json").read_text())
        add("chronological", clabel, label, feats, m[m.split == "test"],
            sum(r["train_seconds"] for r in js["runs"]) / len(js["runs"]), max(r["peak_rss_mb"] for r in js["runs"]))

if not rows:
    sys.exit(f"no result folders found in {R.resolve()}")
df = pd.DataFrame(rows)
df.to_csv(R / "baseline_comparison.csv", index=False, float_format="%.4f")


def pm(k, r):
    return f"{r[f'{k}_mean']:.3f} ± {r[f'{k}_std']:.3f}" if r["runs"] > 1 else f"{r[f'{k}_mean']:.3f}"


def fmt_time(s):
    return f"{s:.1f} s" if s < 120 else f"{s / 60:.0f} min"


lines = ["| Split | Cohort | Model | Runs | AUROC | AP (closed) | F1 (closed) | ECE | Brier | Time / run | Peak RAM |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    lines.append(f"| {r.split} | {r.cohort} | {r.model} | {r.runs} | {pm('auroc', r)} | {pm('ap_closed', r)} | "
                 f"{pm('f1_closed', r)} | {pm('ece', r)} | {pm('brier', r)} | {fmt_time(r.train_seconds_per_run)} | "
                 f"{r.peak_ram_mb / 1024:.1f} GB |")
md = "\n".join(lines) + "\n"
(R / "baseline_comparison.md").write_text(md, encoding="utf-8")
print(md)
print(f"wrote {R / 'baseline_comparison.csv'} and {R / 'baseline_comparison.md'}")
