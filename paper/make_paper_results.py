#!/usr/bin/env python3
"""Build every results table and figure for the Group 8 final report from the runs that exist.

Run from the repo root:
    python paper/make_paper_results.py
    python paper/make_paper_results.py --run-baselines     # also run the tabular baselines if missing

Reads (anything missing is skipped, never fatal):
  results/*__seed*.json      ccproj runs: 06 (logreg, lightgbm), 07 (graphsage, gat, hgnn), 08 (CC model + ablations)
  baselines/results/tabular/ tabular baselines to the report spec (both splits, 5 seeds)
  baselines/results/graphsage_*/   GraphSAGE on the 2-cells-branch complex (side result)
  cc_data/                   the complex built by ccproj/05_build_cc.py (Table X coverage, majority row)

Writes paper/output/:
  tables.md     every report table (IX-XIV) + key findings, readable on GitHub
  tables.tex    the same tables in LaTeX (IEEE style), ready to paste into the report
  STATUS.md     what is filled, what is missing and why, and the commands that fill it
  numbers.json  every number used, for writing the text
  fig2_roc_pr.pdf/.png, fig3_calibration.pdf/.png   for every model whose per-PR predictions exist

Rule: every row of one table is scored on the same test PRs. If the ccproj runs use the full
cohort, the tabular rows come from baselines/ (tuned to the report spec); if they use a sample,
all rows of Tables XI-XII come from ccproj on that sample, and the full-data baselines are
reported in a separate reference table.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS = ["auroc", "ap_merged", "ap_closed", "precision_closed", "recall_closed", "f1_closed",
           "f1_macro", "ece", "brier"]
LOWER_IS_BETTER = {"ece", "brier"}
LABEL = {"majority": "Majority class", "logreg": "Logistic Regression", "lightgbm": "LightGBM",
         "graphsage": "GraphSAGE", "gat": "GAT", "hgnn": "HGNN", "ccnn": "CC model (ours)",
         "logreg_balanced": "Logistic Regression (class-balanced)",
         "graphsage_2cells": "GraphSAGE (2-cells-branch complex)"}
MAIN_ORDER = ["majority", "logreg", "lightgbm", "graphsage", "gat", "hgnn", "ccnn"]
ABLATIONS = [("(1) 0/1-cells only", "ccnn_no_2cells"), ("(2) + code-change 2-cells", None),
             ("(3) + review 2-cells", None), ("(4) full model", "ccnn"), ("(5) shuffled 2-cells", None),
             ("Extra: PR-only read-out (rank 0)", "ccnn_rank0_readout")]
C2_NAMES = {"C1": "Code-change (PR-Commit-File)", "C2": "Review (PR-Review-Reviewer)",
            "C3": "Review comment (Review-Comment-Person)", "C4": "Comment-Commit-File",
            "C5": "Commit author (PR-Commit-Person)", "C6": "PR author (PR-Repository-Person)"}
EXPECTED_SEEDS = 5
SHORT = {"graphsage_2cells": "GraphSAGE (2-cells complex)"}   # figure legends
# fixed model -> colour (validated categorical palette, fixed order) + line style for print/CVD
STYLE = {"ccnn": ("#257de0", "-"), "lightgbm": ("#f47230", "--"), "logreg": ("#00b894", "-."),
         "graphsage": ("#f2a600", ":"), "gat": ("#ee7fac", (0, (5, 1, 1, 1))),
         "hgnn": ("#008a17", (0, (3, 1, 1, 1, 1, 1))), "graphsage_2cells": ("#6a4ce2", (0, (1, 1)))}


# ----------------------------------------------------------------------------- loading

def load_ccproj(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(d.glob("*__seed*.json")):
        r = json.loads(f.read_text())
        row = {"model": r["model"], "seed": r.get("seed", 0), "source": "ccproj",
               "train_seconds": r.get("train_seconds"), "peak_memory_mb": r.get("peak_memory_mb"),
               "gpu_peak_memory_mb": r.get("gpu_peak_memory_mb"), "n_params": r.get("n_params"),
               "epochs_run": r.get("epochs_run"), "n": r.get("test_n"),
               "closed_rate": 1 - r["test_merge_rate"] if "test_merge_rate" in r else np.nan}
        row.update({k: r.get(f"test_{k}", np.nan) for k in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def load_tabular(d: Path) -> pd.DataFrame:
    f = d / "tabular" / "metrics.csv"
    if not f.exists():
        return pd.DataFrame()
    m = pd.read_csv(f)
    m = m[m.part == "test"].rename(columns={"macro_f1": "f1_macro", "peak_ram_mb": "peak_memory_mb"})
    m["source"] = "baselines"
    return m


def load_graphsage_side(d: Path) -> pd.DataFrame:
    rows = []
    for g in sorted(d.glob("graphsage_entity_prs-all_seed-0_L2_*x2-all*")):
        m = pd.read_csv(g / "metrics.csv")
        runs = {r["seed"]: r for r in json.loads((g / "results.json").read_text())["runs"]}
        for _, r in m[m.split == "test"].iterrows():
            rows.append({"model": "graphsage_2cells", "seed": r.seed, "source": "baselines",
                         "train_seconds": runs[r.seed]["train_seconds"], "peak_memory_mb": runs[r.seed]["peak_rss_mb"],
                         "n": r.n, "closed_rate": r.closed_rate, "f1_macro": r.macro_f1,
                         **{k: r[k] for k in METRICS if k != "f1_macro"}})
    return pd.DataFrame(rows)


def coverage(cc: Path) -> tuple[pd.DataFrame | None, dict]:
    """Table X: for each 2-cell type, how many PRs have at least one, and how many per PR."""
    if not (cc / "train" / "cells2.parquet").exists():
        return None, {}
    per_type, n_prs, info = {}, 0, {}
    for s in ["train", "val", "test"]:
        if not (cc / s / "cells2.parquet").exists():
            continue
        c0 = pd.read_parquet(cc / s / "cells0.parquet")
        c1 = pd.read_parquet(cc / s / "cells1.parquet")
        c2 = pd.read_parquet(cc / s / "cells2.parquet")
        typ = c0["type"].to_numpy()
        n_prs += int((typ == "pr").sum())
        owner = np.full(len(c0), -1)                      # 0-cell -> its PR 0-cell
        owner[typ == "pr"] = np.flatnonzero(typ == "pr")

        def link(t, child):                               # propagate PR ownership along 1-cells of type t
            e = c1[c1["type"] == t]
            u, v = e.u.to_numpy(), e.v.to_numpy()
            parent_is_u = typ[v] == child
            par, ch = np.where(parent_is_u, u, v), np.where(parent_is_u, v, u)
            owner[ch] = owner[par]
        link("PR-Review", "review")
        link("Review-Comment", "comment")
        mem = c2[["i1", "i2", "i3"]].to_numpy()
        own = owner[mem]
        pr = np.where(own[:, 0] >= 0, own[:, 0], np.where(own[:, 1] >= 0, own[:, 1], own[:, 2]))
        code = c2["type"].str.split(" ").str[0].to_numpy()
        for t in np.unique(code):
            sel = (code == t) & (pr >= 0)
            per_type.setdefault(t, []).append(pd.Series(pr[sel]).value_counts().to_numpy())
        info[s] = int((typ == "pr").sum())
    rows = []
    for t in sorted(per_type):
        counts = np.concatenate(per_type[t])
        rows.append({"type": t, "name": C2_NAMES.get(t, t), "prs_with_any": int(len(counts)),
                     "share": len(counts) / n_prs, "median_per_pr": float(np.median(counts)),
                     "mean_per_pr_all": float(counts.sum() / n_prs), "cells": int(counts.sum())})
    return pd.DataFrame(rows), {"prs": n_prs, "per_split": info}


# ----------------------------------------------------------------------------- aggregation

def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for model, d in df.groupby("model"):
        e = {"runs": int(len(d)), "seeds": sorted(int(s) for s in d.seed), "n": int(d.n.iloc[0]),
             "closed_rate": float(d.closed_rate.iloc[0])}
        for k in METRICS:
            v = d[k].astype(float)
            e[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        for k in ["train_seconds", "peak_memory_mb", "gpu_peak_memory_mb", "n_params", "n_trees"]:
            if k in d and d[k].notna().any():
                e[k] = float(d[k].astype(float).max() if "memory" in k else d[k].astype(float).mean())
        out[model] = e
    return out


def majority_row(n: int, closed_rate: float, train_merge_rate: float | None) -> dict:
    """Constant prediction = training merge rate (Brier/ECE need that rate; the rest does not)."""
    mr = 1 - closed_rate
    vals = {"auroc": 0.5, "ap_merged": mr, "ap_closed": closed_rate, "precision_closed": 0.0,
            "recall_closed": 0.0, "f1_closed": 0.0, "f1_macro": mr / (1 + mr)}
    if train_merge_rate is not None:
        p = train_merge_rate
        vals["brier"], vals["ece"] = mr * (1 - p) ** 2 + (1 - mr) * p ** 2, abs(p - mr)
    e = {"runs": 1, "seeds": [0], "n": n, "closed_rate": closed_rate}
    e.update({k: {"mean": v, "std": 0.0} for k, v in vals.items()})
    return e


# ----------------------------------------------------------------------------- formatting

def cell(e: dict | None, k: str, tex: bool = False, bold: bool = False) -> str:
    if e is None or k not in e or e[k] is None or (isinstance(e[k], dict) and np.isnan(e[k]["mean"])):
        return "--" if tex else "–"
    v = e[k]
    s = f"{v['mean']:.3f}" + ((r"$\pm$" if tex else " ± ") + f"{v['std']:.3f}" if e["runs"] > 1 else "")
    if bold:
        s = rf"\textbf{{{s}}}" if tex else f"**{s}**"
    return s


def best_of(entries: dict, keys: list[str], cols: list[str]) -> dict:
    best = {}
    for c in cols:
        vals = {m: entries[m][c]["mean"] for m in keys if m in entries and m != "majority"
                and isinstance(entries[m].get(c), dict) and not np.isnan(entries[m][c]["mean"])}
        if len(vals) > 1:
            f = min if c in LOWER_IS_BETTER else max
            best[c] = f(vals, key=vals.get)
    return best


def table(title: str, label: str, caption: str, header: list[str], rows: list[list[str]], note: str = "") -> tuple[str, str]:
    md = [f"### {title}", "", caption, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if note:
        md += ["", note]
    def esc(s: str) -> str:
        for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("~", r"$\sim$"), ("±", r"$\pm$"),
                     ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("–", "--")]:
            s = s.replace(a, b)
        return s
    wide = len(header) >= 7                       # wide tables span both IEEE columns
    env = "table*" if wide else "table"
    tex = [rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
           r"\resizebox{\textwidth}{!}{%" if wide else r"\small",
           r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\hline",
           " & ".join(esc(h) for h in header) + r" \\", r"\hline"]
    tex += [" & ".join(c if c.startswith(("\\textbf", "--")) or "$" in c else esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\hline", r"\end{tabular}" + ("}" if wide else "")]
    if note:
        tex.append(rf"\\[2pt]{{\footnotesize {esc(note)}}}")
    tex.append(rf"\end{{{env}}}")
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def secs(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.1f} s" if x < 120 else (f"{x / 60:.0f} min" if x < 7200 else f"{x / 3600:.1f} h")


def gb(x) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x / 1024:.1f} GB" if x >= 1024 else f"{x:.0f} MB")


# ----------------------------------------------------------------------------- figures

def figures(pred_sets: dict, out: Path, subtitle: str) -> list[str]:
    """pred_sets: model -> (y, p_merged), all on the same test PRs."""
    if not pred_sets:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    order = [m for m in ["ccnn", "lightgbm", "logreg", "graphsage", "gat", "hgnn", "graphsage_2cells"] if m in pred_sets]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.9))
    y0, _ = pred_sets[order[0]]
    for m in order:
        y, p = pred_sets[m]
        col, ls = STYLE[m]
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=col, ls=ls, lw=1.5, label=SHORT.get(m, LABEL[m]))
        prec, rec, _ = precision_recall_curve(1 - y, 1 - p)            # closed class
        a2.plot(rec, prec, color=col, ls=ls, lw=1.5, label=SHORT.get(m, LABEL[m]))
    a1.plot([0, 1], [0, 1], color="#9c9c9c", lw=0.8, ls="--", label="Chance")
    a2.axhline(1 - y0.mean(), color="#9c9c9c", lw=0.8, ls="--", label="Chance")
    a1.set(xlabel="False positive rate", ylabel="True positive rate (merged)", title="ROC", xlim=(0, 1), ylim=(0, 1.01))
    a2.set(xlabel="Recall (closed without merge)", ylabel="Precision (closed)", title="Precision-recall, closed class",
           xlim=(0, 1), ylim=(0, 1.01))
    for a in (a1, a2):
        a.grid(color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    a2.legend(loc="upper right", fontsize=7)
    fig.suptitle(subtitle, fontsize=8, color="#666666", y=0.995)
    fig.tight_layout()
    files = []
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"fig2_roc_pr.{ext}", dpi=200, bbox_inches="tight")
        files.append(f"fig2_roc_pr.{ext}")
    plt.close(fig)

    fig, a = plt.subplots(figsize=(3.5, 3.1))
    edges = np.linspace(0, 1, 11)
    for m in order:
        y, p = pred_sets[m]
        col, ls = STYLE[m]
        b = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        xs = [p[b == i].mean() for i in range(10) if (b == i).sum() >= 20]
        ys = [y[b == i].mean() for i in range(10) if (b == i).sum() >= 20]
        a.plot(xs, ys, color=col, ls=ls, lw=1.5, marker="o", ms=4, label=SHORT.get(m, LABEL[m]))
    a.plot([0, 1], [0, 1], color="#9c9c9c", lw=0.8, ls="--", label="Perfect calibration")
    a.set(xlabel="Predicted merge probability (bin mean)", ylabel="Observed merge rate", xlim=(0, 1), ylim=(0, 1.01),
          title="Reliability (10 bins, ≥20 PRs each)")
    a.grid(color="#e6e6e6", lw=0.6)
    a.set_axisbelow(True)
    a.legend(loc="upper left", fontsize=6.5)
    fig.text(0.5, -0.02, subtitle, ha="center", fontsize=7, color="#666666")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"fig3_calibration.{ext}", dpi=200, bbox_inches="tight")
        files.append(f"fig3_calibration.{ext}")
    plt.close(fig)
    return files


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ccproj-results", default=str(ROOT / "results"))
    ap.add_argument("--baselines", default=str(ROOT / "baselines" / "results"))
    ap.add_argument("--cc-data", default=str(ROOT / "cc_data"))
    ap.add_argument("--ccproj-code", default=str(ROOT / "ccproj"))
    ap.add_argument("--out", default=str(ROOT / "paper" / "output"))
    ap.add_argument("--run-baselines", action="store_true",
                    help="run baselines/train_tabular_baselines.py first if its results are missing")
    args = ap.parse_args()
    out, bdir, cc = Path(args.out), Path(args.baselines), Path(args.cc_data)
    out.mkdir(parents=True, exist_ok=True)
    status, numbers = [], {}

    if args.run_baselines and not (bdir / "tabular" / "metrics.csv").exists():
        script = ROOT / "baselines" / "train_tabular_baselines.py"
        print(f"running {script} ...", flush=True)
        subprocess.run([sys.executable, str(script), "--out-dir", str(bdir / "tabular")], check=True)

    ccp, tab, side = load_ccproj(Path(args.ccproj_results)), load_tabular(bdir), load_graphsage_side(bdir)
    tab_time = tab[tab.split == "time"] if len(tab) else tab
    tab_repo = tab[tab.split == "repo"] if len(tab) else tab
    full_n = int(tab_time.n.iloc[0]) if len(tab_time) else None
    train_mr = float(np.load(cc / "train" / "y.npy").mean()) if (cc / "train" / "y.npy").exists() else None

    # ---- choose the cohort of the main tables (every row on the same test PRs)
    if len(ccp):
        ns = ccp.n.value_counts()
        cohort_n = int(ns.index[0])
        if len(ns) > 1:
            status.append(f"⚠️ ccproj results come from different cohorts (test sizes {ns.to_dict()}); "
                          f"using the {cohort_n:,}-PR test set and ignoring the rest. Delete stale results/*.json.")
            ccp = ccp[ccp.n == cohort_n]
    else:
        cohort_n = full_n
    full = full_n is not None and cohort_n == full_n
    S_cc = summarize(ccp) if len(ccp) else {}
    S_tab = summarize(tab_time[tab_time.model != "majority"]) if len(tab_time) else {}
    S_repo = summarize(tab_repo[tab_repo.model != "majority"]) if len(tab_repo) else {}
    main = {}
    if full and S_tab:
        main.update({k: v for k, v in S_tab.items() if k in ("logreg", "lightgbm")})
        maj = tab_time[tab_time.model == "majority"]
        if len(maj):
            main["majority"] = summarize(maj)["majority"]
    main.update({k: v for k, v in S_cc.items() if k in MAIN_ORDER and k not in main})
    if "majority" not in main and cohort_n:
        cr = next((e["closed_rate"] for e in main.values()), None)
        if cr is not None:
            main["majority"] = majority_row(cohort_n, cr, train_mr if not full else None)
    cohort_label = (f"all 87,487 PRs (test: {cohort_n:,} PRs)" if full else
                    f"sample cohort (test: {cohort_n:,} PRs, about {round(cohort_n * main['majority']['closed_rate']):,} closed)"
                    if cohort_n and main else "no results")
    numbers["cohort"] = {"full_data": bool(full), "test_prs": cohort_n,
                         "closed_rate": main.get("majority", {}).get("closed_rate")}
    numbers["table_xi"] = main

    md_parts, tex_parts = [], []

    def emit(t):
        md_parts.append(t[0]); tex_parts.append(t[1])

    # ---- Table XI
    cols = ["auroc", "ap_merged", "ap_closed", "precision_closed", "recall_closed", "f1_closed", "ece", "brier"]
    best = best_of(main, MAIN_ORDER, cols)
    rows = [[LABEL[m]] + [cell(main.get(m), c, bold=best.get(c) == m) for c in cols] for m in MAIN_ORDER]
    rows_tex = [[LABEL[m]] + [cell(main.get(m), c, tex=True, bold=best.get(c) == m) for c in cols] for m in MAIN_ORDER]
    hdr = ["Model", "AUROC", "AP_merged", "AP_closed", "Precision", "Recall", "F1", "ECE", "Brier"]
    cap = (f"Test results, chronological split, {cohort_label}. Mean ± std over seeds. Precision, recall and F1 are for "
           f"the closed-without-merge class at the threshold that maximises validation macro-F1. Best in bold.")
    note = "Rows with – have no results yet (see STATUS.md)." if any(m not in main for m in MAIN_ORDER) else ""
    md_t, _ = table("Table XI: comparison with baselines (chronological split)", "tab:main", cap, hdr, rows, note)
    _, tex_t = table("", "tab:main", cap, [h.replace("AP_merged", r"$\mathrm{AP}_{\mathrm{merged}}$")
                                           .replace("AP_closed", r"$\mathrm{AP}_{\mathrm{closed}}$") for h in hdr], rows_tex, note)
    emit((md_t, tex_t))

    # ---- full-data reference (when the main table is a sample)
    if not full and S_tab:
        ref = {**S_tab}
        maj = tab_time[tab_time.model == "majority"]
        if len(maj):
            ref["majority"] = summarize(maj)["majority"]
        if len(side):
            ref.update(summarize(side))
        order = [m for m in ["majority", "logreg", "lightgbm", "graphsage_2cells"] if m in ref]
        rows = [[LABEL[m]] + [cell(ref[m], c) for c in ["auroc", "ap_closed", "f1_closed", "ece", "brier"]] for m in order]
        rt = [[LABEL[m]] + [cell(ref[m], c, tex=True) for c in ["auroc", "ap_closed", "f1_closed", "ece", "brier"]] for m in order]
        cap = f"Full-data reference: baselines on all 87,487 PRs, chronological split (test: {full_n:,} PRs)."
        emit((table("Reference table: full-data baselines", "tab:fullref", cap,
                    ["Model", "AUROC", "AP_closed", "F1", "ECE", "Brier"], rows)[0],
              table("", "tab:fullref", cap, ["Model", "AUROC", r"$\mathrm{AP}_{\mathrm{closed}}$", "F1", "ECE", "Brier"], rt)[1]))
        numbers["full_data_reference"] = ref

    # ---- Table XII ablations
    abl = {name: (S_cc.get(key) if key else None) for name, key in ABLATIONS}
    rows, rt = [], []
    for name, key in ABLATIONS:
        e = abl[name]
        if not key:
            r = [name, "not implemented in ccproj", "–", "–"]
        elif not e:
            r = [name, "–", "–", "–"]
        else:
            r = [name] + [cell(e, c) for c in ["auroc", "ap_closed", "f1_closed"]]
        rows.append(r)
        rt.append([name] + ([cell(e, c, tex=True) for c in ["auroc", "ap_closed", "f1_closed"]] if e
                            else [x.replace("–", "--") for x in r[1:]]))
    cap = f"Ablation of the CC model, chronological test split, {cohort_label}."
    emit((table("Table XII: ablations", "tab:ablation", cap, ["Variant", "AUROC", "AP_closed", "F1"], rows)[0],
          table("", "tab:ablation", cap, ["Variant", "AUROC", r"$\mathrm{AP}_{\mathrm{closed}}$", "F1"], rt)[1]))
    numbers["table_xii"] = {n: e for n, e in abl.items() if e}

    # ---- Table XIII repo-disjoint
    rep = {**S_repo}
    maj = tab_repo[tab_repo.model == "majority"] if len(tab_repo) else tab_repo
    if len(maj):
        rep["majority"] = summarize(maj)["majority"]
    order = ["logreg", "lightgbm", "graphsage", "gat", "hgnn", "ccnn"]
    bestr = best_of(rep, order, ["auroc", "ap_closed", "f1_closed"])
    rows = [[LABEL[m]] + ([cell(rep[m], c, bold=bestr.get(c) == m) for c in ["auroc", "ap_closed", "f1_closed"]]
                          if m in rep else ["not run", "–", "–"]) for m in order]
    rt = [[LABEL[m]] + ([cell(rep[m], c, tex=True, bold=bestr.get(c) == m) for c in ["auroc", "ap_closed", "f1_closed"]]
                        if m in rep else ["not run", "--", "--"]) for m in order]
    n_rep = int(tab_repo.n.iloc[0]) if len(tab_repo) else None
    cap = (f"Test results, repository-disjoint split, all 87,487 PRs (test: {n_rep:,} PRs)." if n_rep else
           "Test results, repository-disjoint split.")
    emit((table("Table XIII: repository-disjoint split", "tab:repo", cap, ["Model", "AUROC", "AP_closed", "F1"], rows,
                "Graph and CC models: ccproj builds only chronological complexes, so they have no repo-disjoint runs.")[0],
          table("", "tab:repo", cap, ["Model", "AUROC", r"$\mathrm{AP}_{\mathrm{closed}}$", "F1"], rt,
                "Graph and CC models: not run on this split.")[1]))
    numbers["table_xiii"] = rep

    # ---- Table XIV cost
    rows = []
    for m in [x for x in MAIN_ORDER if x != "majority"]:
        e = main.get(m)
        if not e:
            rows.append([LABEL[m], "–", "–", "–"]); continue
        par = ("–" if "n_params" not in e else
               f"{int(e['n_params']):,} weights" if m == "logreg" and e["n_params"] < 1000 else
               f"{int(e.get('n_trees', 0))} trees, ~{int(e['n_params']):,} leaves" if m == "lightgbm" and "n_trees" in e else
               f"{int(e['n_params']):,}")
        mem = gb(e.get("peak_memory_mb")) + (f" (GPU {gb(e['gpu_peak_memory_mb'])})" if e.get("gpu_peak_memory_mb") else "")
        rows.append([LABEL[m], par, secs(e.get("train_seconds")), mem])
    cap = f"Training cost per run, {cohort_label}. Peak memory is the whole process. Hardware: [fill in]."
    emit(table("Table XIV: training cost", "tab:cost", cap, ["Model", "Parameters", "Train time", "Peak memory"], rows))

    # ---- Table IX hyper-parameters
    rows = []
    tj = bdir / "tabular" / "results.json"
    if tj.exists():
        j = json.loads(tj.read_text()); a, sel = j["args"], j["selected"]
        g = lambda m, k: " / ".join(str(sel[s][m][k]) for s in ["time", "repo"] if s in sel and m in sel[s])  # noqa: E731
        trees = " / ".join(f"{min(sel[s]['lightgbm']['n_estimators_early_stopped'])}-{max(sel[s]['lightgbm']['n_estimators_early_stopped'])}"
                           for s in ["time", "repo"] if s in sel)
        rows += [["Logistic Regression", "C (inverse L2)", str(a["lr_C"]), g("logreg", "C")],
                 ["LightGBM", "num. leaves", str(a["lgbm_leaves"]), g("lightgbm", "num_leaves")],
                 ["LightGBM", "learning rate", str(a["lgbm_lr"]), g("lightgbm", "learning_rate")],
                 ["LightGBM", "num. estimators", f"early stopping (max {a['lgbm_max_trees']})", trees],
                 ["LightGBM", "min. child samples", str(a["lgbm_min_child"]), g("lightgbm", "min_child_samples")]]
    code = Path(args.ccproj_code)

    def defaults(fname):
        f = code / fname
        if not f.exists():
            return {}
        return {m.group(1): m.group(2) for m in re.finditer(r'add_argument\("--([\w-]+)",[^)]*?default=([^,)]+)', f.read_text())}
    d7, d8 = defaults("07_graph_baselines.py"), defaults("08_ccnn.py")
    if d7:
        rows += [["GraphSAGE / GAT / HGNN", "hidden dim.", "fixed", d7.get("hidden", "?")],
                 ["GraphSAGE / GAT / HGNN", "learning rate / weight decay", "fixed", f"{d7.get('lr')} / {d7.get('weight-decay')}"],
                 ["GraphSAGE / GAT / HGNN", "epochs (early stop patience)", "fixed", f"≤{d7.get('epochs')} ({d7.get('patience')})"]]
    if d8:
        rows += [["CC model", "HOA layers / hidden / output dim.", "fixed (HAID)", f"2 / {d8.get('hidden')} / {d8.get('out')}"],
                 ["CC model", "learning rate / weight decay", "fixed (HAID)", f"{d8.get('lr')} / {d8.get('weight-decay')}"],
                 ["CC model", "dropout", "fixed", d8.get("dropout", "?")],
                 ["CC model", "epochs (early stop patience)", "fixed", f"≤{d8.get('epochs')} ({d8.get('patience')})"]]
    cap = ("Hyper-parameters. Tabular baselines: grid search, selected by validation AP (closed); "
           "selected values given as chronological / repository-disjoint. Neural models: fixed values from the code.")
    emit(table("Table IX: hyper-parameters", "tab:hparams", cap, ["Model", "Hyperparameter", "Range", "Selected"], rows))

    # ---- Table X coverage
    cov, cinfo = coverage(cc)
    if cov is not None:
        rows = [[r["name"], f"{r.prs_with_any:,} ({100 * r.share:.1f}%)", f"{r.median_per_pr:g}", f"{r.mean_per_pr_all:.2f}"]
                for _, r in cov.iterrows()]
        cap = (f"Coverage of 2-cells at the first-review cutoff ({cinfo['prs']:,} PRs in the built complex). "
               f"Median over PRs that have at least one cell of that type.")
        emit(table("Table X: coverage of higher-order cells", "tab:coverage", cap,
                   ["2-cell type", "PRs with ≥1", "Cells per PR (median)", "Cells per PR (mean, all PRs)"], rows))
        numbers["table_x"] = cov.to_dict(orient="records")
        if cinfo["prs"] < 87487:
            status.append(f"Table X is computed on the {cinfo['prs']:,} PRs in cc_data/ (a sample). "
                          f"Rebuild the complex on all PRs for full-cohort coverage.")
    else:
        status.append("Table X: no cc_data/ found. Build the complex (python ccproj/05_build_cc.py) and re-run.")

    # ---- side result
    if len(side):
        e = summarize(side)["graphsage_2cells"]
        numbers["side_graphsage_2cells"] = e
        md_parts.append(f"### Side result: GraphSAGE on the 2-cells-branch complex\n\nAll 87,487 PRs, chronological split, "
                        f"{e['runs']} seeds: AUROC {cell(e, 'auroc')}, AP_closed {cell(e, 'ap_closed')}, F1 {cell(e, 'f1_closed')}. "
                        f"Different complex from the CC model's, so it is not a row of Table XI.\n")

    # ---- figures (per-PR predictions exist for the baselines/ runs only)
    preds = {}
    tdir = bdir / "tabular"
    for m in ["logreg", "lightgbm"]:
        f = tdir / f"test_predictions_time_{m}_seed0.csv"
        if f.exists():
            p = pd.read_csv(f).sort_values("pr_id")
            preds[m] = (p.y.to_numpy(), p.p_merged.to_numpy())
    gdir = next(iter(sorted(bdir.glob("graphsage_entity_prs-all_seed-0_L2_*x2-all*"))), None)
    if gdir and (gdir / "test_predictions_seed0.csv").exists() and preds:
        g = pd.read_csv(gdir / "test_predictions_seed0.csv")
        if len(g) == len(next(iter(preds.values()))[0]):
            preds["graphsage_2cells"] = (g.y.to_numpy(), g.p_merged.to_numpy())
    figs = figures(preds, out, "All 87,487 PRs, chronological test split (13,123 PRs), seed 0") if preds else []

    # ---- key findings
    kf = []
    base = {m: main[m] for m in ["logreg", "lightgbm", "graphsage", "gat", "hgnn"] if m in main}
    if base:
        bm = max(base, key=lambda m: base[m]["auroc"]["mean"])
        ba = max(base, key=lambda m: base[m]["ap_closed"]["mean"])
        kf.append(f"Best baseline by AUROC: {LABEL[bm]} ({cell(base[bm], 'auroc')}); by AP_closed: {LABEL[ba]} "
                  f"({cell(base[ba], 'ap_closed')}; chance = {main['majority']['closed_rate']:.3f}).")
        if "ccnn" in main:
            c = main["ccnn"]
            for k, ref in [("auroc", bm), ("ap_closed", ba)]:
                d = c[k]["mean"] - base[ref][k]["mean"]
                noise = 2 * np.hypot(c[k]["std"], base[ref][k]["std"])
                verdict = ("larger than" if abs(d) > noise else "within") + " twice the seed-to-seed spread"
                verdict += "" if c["runs"] > 1 and base[ref]["runs"] > 1 else " (spread unknown: need several seeds)"
                name = {"auroc": "AUROC", "ap_closed": "AP_closed"}[k]
                kf.append(f"CC model {name}: {cell(c, k)} vs {LABEL[ref]} {cell(base[ref], k)}: difference {d:+.3f}, {verdict}.")
        else:
            kf.append("CC model: no results yet, so RQ1 cannot be answered from these files.")
    if abl.get("(1) 0/1-cells only") and abl.get("(4) full model"):
        d = abl["(4) full model"]["ap_closed"]["mean"] - abl["(1) 0/1-cells only"]["ap_closed"]["mean"]
        kf.append(f"2-cells (full model vs 0/1-cells only): AP_closed difference {d:+.3f}.")
    if not full and cohort_n:
        kf.append(f"Main tables use a sample: only about {round(cohort_n * main['majority']['closed_rate'])} closed PRs in its "
                  f"test set, so differences of a few points in AP_closed may be noise.")
    if S_repo and S_tab and "lightgbm" in S_repo and "lightgbm" in S_tab:
        kf.append(f"LightGBM on unseen repositories: AUROC {cell(S_repo['lightgbm'], 'auroc')} vs {cell(S_tab['lightgbm'], 'auroc')} "
                  f"on later PRs (chronological).")
    numbers["key_findings"] = kf

    # ---- STATUS
    st = ["# Results status", "", f"Main tables: {cohort_label}.", ""]
    for m in MAIN_ORDER[1:]:
        e = main.get(m)
        src = "baselines/" if (full and m in ("logreg", "lightgbm")) else "ccproj results/"
        if not e:
            st.append(f"- ❌ {LABEL[m]}: no results")
        elif m in ("logreg",) and src == "baselines/":
            st.append(f"- ✅ {LABEL[m]}: deterministic, 1 run ({src})")
        else:
            mark = "✅" if e["runs"] >= EXPECTED_SEEDS else "⚠️"
            st.append(f"- {mark} {LABEL[m]}: {e['runs']} of {EXPECTED_SEEDS} seeds ({src})")
    st.append(f"- {'✅' if S_repo else '❌'} Repository-disjoint split: tabular baselines "
              f"{'done' if S_repo else 'missing'}; graph and CC models not supported by ccproj (chronological complexes only)")
    st.append(f"- {'✅' if any(abl[n] for n, k in ABLATIONS if k) else '❌'} Ablations: "
              + ", ".join(f"{n} {'✅' if abl[n] else ('❌' if k else '(not implemented)')}" for n, k in ABLATIONS))
    st.append(f"- {'✅' if cov is not None else '❌'} Table X coverage")
    st.append(f"- Figures: {', '.join(figs) if figs else 'none'}; curves include "
              f"{', '.join(LABEL[m] for m in preds) or 'no models'}. ccproj does not save per-PR predictions, so its models "
              f"cannot appear in Figs. 2-3 until it does. Fig. 4 (training curves): ccproj does not save per-epoch history.")
    st += [""] + status + ["", "## Commands that fill the gaps", "",
                           "```bash",
                           "python ccproj/05_build_cc.py                        # all PRs (needs the fixed builder, >8 GB RAM)",
                           "python ccproj/09_run_all.py --seeds 0 1 2 3 4       # baselines + CC model + ablations, 5 seeds",
                           "python baselines/train_tabular_baselines.py         # tabular baselines, both splits (~1.5 min)",
                           "python paper/make_paper_results.py                  # rebuild every table and figure",
                           "```", "",
                           "Commit `results/*.json` (small) so anyone can rebuild the tables without re-training."]
    (out / "STATUS.md").write_text("\n".join(st) + "\n", encoding="utf-8")

    head = ["# Results for the final report", "", "Generated by `paper/make_paper_results.py`. Do not edit by hand.", "",
            "## Key findings", ""] + [f"- {k}" for k in kf] + [""]
    (out / "tables.md").write_text("\n".join(head) + "\n" + "\n".join(md_parts), encoding="utf-8")
    (out / "tables.tex").write_text("% Generated by paper/make_paper_results.py\n% Needs \\usepackage{graphicx} for \\resizebox.\n\n"
                                    + "\n".join(tex_parts), encoding="utf-8")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float))
    print("\n".join(head[4:]))
    print("\n".join(st[:st.index("## Commands that fill the gaps")]))
    print(f"\nwrote {out}: tables.md, tables.tex, STATUS.md, numbers.json" + (", " + ", ".join(figs) if figs else ""))


if __name__ == "__main__":
    main()
