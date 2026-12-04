"""Tabular baselines for the final report: Logistic Regression and LightGBM on the 53 PR-level features.

CSC 7333 Group 8, Member 3. Follows the report's baseline spec (Sec. V-E, VI):
  * inputs: the 53 PR-level features of data/pr_features.parquet (Appendix B), preprocessed exactly
    like the PR 0-cells in ccproj/05_build_cc.py: log1p for non-negative numeric columns, median
    imputation, standardisation (all fit on the training partition only), one-hot agent and
    first-review state -> 60 columns
  * splits: chronological (split_time) and repository-disjoint (split_repo), 70/15/15
  * hyper-parameters chosen by validation average precision of the closed class (AP_closed);
    decision threshold = maximum validation macro-F1; test scored once
  * LightGBM: 5 seeds (mean ± std). Logistic Regression is deterministic (1 run).
  * a majority-class reference row (constant probability = training merge rate)

Reads only data/ (pr_features, splits), so it runs on any branch of the repo.

Usage (from the repo root):
  python baselines/train_tabular_baselines.py                     # both splits, LR + LightGBM
  python baselines/train_tabular_baselines.py --splits time       # chronological only
  python baselines/train_tabular_baselines.py --lr-class-weight balanced   # LR as literally specified

Outputs (default baselines/results/tabular/):
  report_tables.md   rows for report Tables IX, XI, XIII, XIV
  metrics.csv        every run (val + test, all metrics)
  results.json       settings, search spaces, selected values, per-run metrics
  test_predictions_<split>_<model>_seed<k>.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

T0 = time.time()
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
HERE = Path(__file__).resolve().parent
NOT_FEATURES = {"pr_id", "repo_id", "cutoff_ts", "label", "split_time", "split_repo"}
REVIEW_STATES = ["APPROVED", "CHANGES_REQUESTED", "COMMENTED"]
SPLIT_COL = {"time": "split_time", "repo": "split_repo"}


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def peak_rss_mb() -> float:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if platform.system() != "Darwin" else r / 1024 ** 2
    except ImportError:                                   # Windows
        try:
            import psutil
            mi = psutil.Process().memory_info()
            return getattr(mi, "peak_wset", mi.rss) / 2 ** 20
        except ImportError:
            return float("nan")


# ------------------------------------------------- features (same as ccproj pr_table)

def onehot(values, vocab):
    v = pd.Series(values).astype("string").fillna("")
    return np.stack([(v == x).to_numpy() for x in vocab], axis=1).astype(np.float32)


def pr_table(prs: pd.DataFrame, fit: dict | None = None):
    num = [c for c in prs.columns if c not in NOT_FEATURES and c not in ("agent", "first_review_state")
           and pd.api.types.is_numeric_dtype(prs[c])]
    X = prs[num].astype(float)
    if fit is None:
        fit = {"nonneg": [c for c in X.columns if (X[c].dropna() >= 0).all()], "med": X.median(),
               "cols": list(X.columns), "agents": sorted(prs["agent"].dropna().unique().tolist())}
    X = X.reindex(columns=fit["cols"])
    X[fit["nonneg"]] = np.log1p(X[fit["nonneg"]].clip(lower=0))
    X = X.fillna(fit["med"]).fillna(0).to_numpy(np.float32)
    if "mu" not in fit:
        fit["mu"], fit["sd"] = X.mean(axis=0), X.std(axis=0) + 1e-6
    X = (X - fit["mu"]) / fit["sd"]
    cat = np.concatenate([onehot(prs["agent"].to_numpy(), fit["agents"]),
                          onehot(prs["first_review_state"].to_numpy(), REVIEW_STATES)], axis=1)
    names = fit["cols"] + [f"agent={a}" for a in fit["agents"]] + [f"first_review_state={s}" for s in REVIEW_STATES]
    return np.concatenate([X, cat], axis=1).astype(np.float32), fit, names


# ------------------------------------------------- metrics (same definitions as train_graphsage_1cells.py)

def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def best_threshold(y, p) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.005, 0.995, 199)))
    scores = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    constant = np.unique(p).size == 1
    return {
        "auroc": 0.5 if constant else roc_auc_score(y, p),
        "ap_merged": float(y.mean()) if constant else average_precision_score(y, p),
        "ap_closed": float(1 - y.mean()) if constant else average_precision_score(1 - y, 1 - p),
        "precision_closed": pr[0], "recall_closed": rc[0], "f1_closed": f1[0],
        "precision_merged": pr[1], "recall_merged": rc[1], "f1_merged": f1[1],
        "macro_f1": float(f1.mean()), "brier": brier_score_loss(y, p), "ece": ece(y, p),
        "threshold": thr, "n": int(len(y)), "closed_rate": float(1 - y.mean()),
    }


def ap_closed(y, p) -> float:
    return average_precision_score(1 - y, 1 - p)


# ------------------------------------------------- one split

def run_split(split: str, df: pd.DataFrame, args, out: Path) -> tuple[list, dict]:
    col = SPLIT_COL[split]
    parts = {s: df[df[col] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    Xtr, fit, names = pr_table(parts["train"])
    D = {"train": (Xtr, parts["train"]["label"].to_numpy())}
    for s in ["val", "test"]:
        D[s] = (pr_table(parts[s], fit)[0], parts[s]["label"].to_numpy())
    log(f"--- split={split}: " + ", ".join(f"{s} {len(v[1]):,} (closed {1 - v[1].mean():.3f})" for s, v in D.items())
        + f" | {Xtr.shape[1]} input columns")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D["train"], D["val"], D["test"]
    rows, chosen = [], {}

    def record(model, seed, pv, pt, secs, n_params, extra=None):
        thr = best_threshold(yva, pv)
        for s, y, p in [("val", yva, pv), ("test", yte, pt)]:
            rows.append({"split": split, "model": model, "seed": seed, "part": s, "train_seconds": secs,
                         "peak_ram_mb": peak_rss_mb(), "n_params": n_params, **(extra or {}), **metrics(y, p, thr)})
        pd.DataFrame({"pr_id": parts["test"]["pr_id"], "y": yte, "p_merged": pt}).to_csv(
            out / f"test_predictions_{split}_{model}_seed{seed}.csv", index=False)

    # majority class
    p0 = float(ytr.mean())
    record("majority", 0, np.full(len(yva), p0), np.full(len(yte), p0), 0.0, 1)

    # logistic regression (deterministic): C by validation AP_closed
    for cw in dict.fromkeys([args.lr_class_weight] + (["none", "balanced"] if args.lr_both else [])):
        best = (-np.inf, None, None, 0.0)
        for C in args.lr_C:
            t = time.time()
            m = LogisticRegression(C=C, max_iter=5000, class_weight=None if cw == "none" else "balanced").fit(Xtr, ytr)
            secs = time.time() - t
            s = ap_closed(yva, m.predict_proba(Xva)[:, 1])
            if s > best[0]:
                best = (s, C, m, secs)
        name = "logreg" if cw == "none" else "logreg_balanced"
        chosen[name] = {"C": best[1], "class_weight": cw, "val_ap_closed": best[0]}
        record(name, 0, best[2].predict_proba(Xva)[:, 1], best[2].predict_proba(Xte)[:, 1], best[3],
               Xtr.shape[1] + 1)
        log(f"{name}: C={best[1]} val AP_closed {best[0]:.4f}")

    # LightGBM: grid with seed 0 + early stopping, selected by validation AP_closed; then 5 seeds
    def fit_lgbm(params, seed):
        m = lgb.LGBMClassifier(n_estimators=args.lgbm_max_trees, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1,
                               n_jobs=args.threads or None, **params)
        t = time.time()
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
              callbacks=[lgb.early_stopping(args.lgbm_patience, verbose=False)])
        return m, time.time() - t

    best = (-np.inf, None)
    for lr_, nl, mcs in itertools.product(args.lgbm_lr, args.lgbm_leaves, args.lgbm_min_child):
        params = {"learning_rate": lr_, "num_leaves": nl, "min_child_samples": mcs}
        m, _ = fit_lgbm(params, 0)
        s = ap_closed(yva, m.predict_proba(Xva)[:, 1])
        if s > best[0]:
            best = (s, params)
    chosen["lightgbm"] = {**best[1], "val_ap_closed": best[0]}
    trees = []
    for seed in args.seeds:
        m, secs = fit_lgbm(best[1], seed)
        trees.append(int(m.best_iteration_))
        n_leaves = sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"][:m.best_iteration_])
        record("lightgbm", seed, m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1], secs,
               n_leaves, {"n_trees": int(m.best_iteration_)})
    chosen["lightgbm"]["n_estimators_early_stopped"] = trees
    log(f"lightgbm: {best[1]} val AP_closed {best[0]:.4f}, trees per seed {trees}")
    return rows, {"chosen": chosen, "features": names}


def fmt(d: pd.DataFrame, k: str, std: bool = True) -> str:
    v = d[k]
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if std and len(v) > 1 else f"{v.mean():.3f}"


def report_tables(df: pd.DataFrame, meta: dict, args) -> str:
    te = df[df.part == "test"]
    label = {"majority": "Majority class", "logreg": "Logistic Regression",
             "logreg_balanced": "Logistic Regression (class-balanced)", "lightgbm": "LightGBM"}
    order = [m for m in ["majority", "logreg", "logreg_balanced", "lightgbm"] if m in set(te.model)]
    L = ["# Report table rows (Member 3: tabular baselines)", "",
         "Test split. Mean ± std over seeds for LightGBM (seeds " + ", ".join(map(str, args.seeds))
         + "); Logistic Regression is deterministic. Precision / recall / F1 are for the **closed** class at the",
         "threshold that maximises validation macro-F1. AP_closed chance level = test closed rate.", ""]
    if "time" in set(te.split):
        d0 = te[te.split == "time"]
        L += ["## Table XI: chronological split", "",
              "| Model | AUROC | AP_merged | AP_closed | Precision | Recall | F1 | ECE | Brier |", "|---|---|---|---|---|---|---|---|---|"]
        for m in order:
            d = d0[d0.model == m]
            L.append(f"| {label[m]} | " + " | ".join(fmt(d, k) for k in
                     ["auroc", "ap_merged", "ap_closed", "precision_closed", "recall_closed", "f1_closed", "ece", "brier"]) + " |")
        L += [f"\nTest PRs: {int(d0.n.iloc[0]):,}, closed rate {d0.closed_rate.iloc[0]:.3f}.", ""]
    if "repo" in set(te.split):
        d0 = te[te.split == "repo"]
        L += ["## Table XIII: repository-disjoint split", "", "| Model | AUROC | AP_closed | F1 |", "|---|---|---|---|"]
        for m in order:
            d = d0[d0.model == m]
            L.append(f"| {label[m]} | {fmt(d, 'auroc')} | {fmt(d, 'ap_closed')} | {fmt(d, 'f1_closed')} |")
        L += [f"\nTest PRs: {int(d0.n.iloc[0]):,}, closed rate {d0.closed_rate.iloc[0]:.3f}.", ""]
    L += ["## Table XIV: training cost (chronological split)", "",
          f"Hardware: {platform.processor() or platform.machine()}, {args.cpu_note}. Peak memory = whole process (incl. data).", "",
          "| Model | Parameters | Train time | Peak memory |", "|---|---|---|---|"]
    d0 = te[te.split == ("time" if "time" in set(te.split) else te.split.iloc[0])]
    for m in [x for x in order if x != "majority"]:
        d = d0[d0.model == m]
        par = f"{int(d.n_params.iloc[0])} weights" if m.startswith("logreg") else \
            f"{int(d.n_trees.mean())} trees, ~{int(d.n_params.mean()):,} leaves"
        L.append(f"| {label[m]} | {par} | {d.train_seconds.mean():.1f} s | {d.peak_ram_mb.max() / 1024:.1f} GB |")
    L += ["", "## Table IX: hyper-parameters (selected by validation AP_closed)", "",
          "| Model | Hyperparameter | Range | Selected (chronological / repo-disjoint) |", "|---|---|---|---|"]
    sel = {s: meta[s]["chosen"] for s in meta}
    g = lambda m, k: " / ".join(str(sel[s][m][k]) if m in sel[s] else "–" for s in ["time", "repo"] if s in sel)  # noqa: E731
    for m in [x for x in ["logreg", "logreg_balanced"] if x in order]:
        L.append(f"| {label[m]} | C (inverse L2) | {args.lr_C} | {g(m, 'C')} |")
    if "lightgbm" in order:
        trees = " / ".join(f"{min(sel[s]['lightgbm']['n_estimators_early_stopped'])}–{max(sel[s]['lightgbm']['n_estimators_early_stopped'])}"
                           for s in ["time", "repo"] if s in sel)
        L += [f"| LightGBM | num. leaves | {args.lgbm_leaves} | {g('lightgbm', 'num_leaves')} |",
              f"| LightGBM | learning rate | {args.lgbm_lr} | {g('lightgbm', 'learning_rate')} |",
              f"| LightGBM | num. estimators | early stopping (patience {args.lgbm_patience}, max {args.lgbm_max_trees}) | {trees} |",
              f"| LightGBM | min. child samples | {args.lgbm_min_child} | {g('lightgbm', 'min_child_samples')} |"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--out-dir", default=str(HERE / "results" / "tabular"))
    ap.add_argument("--splits", nargs="+", choices=["time", "repo"], default=["time", "repo"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lr-C", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0, 10.0])
    ap.add_argument("--lr-class-weight", choices=["none", "balanced"], default="none",
                    help="none keeps probabilities calibrated (as in ccproj); balanced = report Sec. V-E wording")
    ap.add_argument("--lr-both", action="store_true", help="also run the other LR weighting as an extra row")
    ap.add_argument("--lgbm-lr", type=float, nargs="+", default=[0.03, 0.1])
    ap.add_argument("--lgbm-leaves", type=int, nargs="+", default=[15, 31, 63])
    ap.add_argument("--lgbm-min-child", type=int, nargs="+", default=[20, 100])
    ap.add_argument("--lgbm-max-trees", type=int, default=3000)
    ap.add_argument("--lgbm-patience", type=int, default=100)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--cpu-note", default="CPU only, no GPU")
    args = ap.parse_args()

    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pf = pd.read_parquet(data / "pr_features.parquet")
    sp_ = pd.read_parquet(data / "splits.parquet")[["pr_id", "split_time", "split_repo"]]
    df = pf.drop(columns=[c for c in ("split_time", "split_repo") if c in pf.columns]).merge(sp_, on="pr_id")
    assert len(df) == len(pf), "every PR needs a split"
    log(f"{len(df):,} PRs, {len([c for c in pf.columns if c not in NOT_FEATURES])} PR-level inputs, from {data}")

    rows, meta = [], {}
    for s in args.splits:
        r, m = run_split(s, df, args, out)
        rows += r; meta[s] = m
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False, float_format="%.6f")
    md = report_tables(res, meta, args)
    (out / "report_tables.md").write_text(md, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(
        {"args": vars(args), "lightgbm": lgb.__version__, "selected": {s: meta[s]["chosen"] for s in meta},
         "input_columns": meta[args.splits[0]]["features"],
         "runs": res.to_dict(orient="records")}, indent=2, default=float))
    print("\n" + md)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
