"""Step 6: tabular baselines (Logistic Regression, LightGBM) on the PR-level feature table.

Uses exactly the PRs, splits and PR features (XPR) saved by 05_build_cc.py, so every model
sees the same examples. XPR is already imputed/scaled with statistics from the training split.
No class weighting: probabilities stay calibrated; the decision threshold is tuned on validation.

Usage:
    python 06_tabular_baselines.py              # both models
    python 06_tabular_baselines.py --model lgbm
"""
import argparse
import warnings

import numpy as np

from common import CC_DIR, SPLITS, Timer, evaluate, pick_threshold, save_result


def load():
    return {s: (np.load(CC_DIR / s / "XPR.npy"), np.load(CC_DIR / s / "y.npy")) for s in SPLITS}


def run(name, make_model, d, seed):
    (Xtr, ytr), (Xva, yva) = d["train"], d["val"]
    model = make_model(ytr)
    with Timer() as t:
        if name == "lightgbm":
            import lightgbm as lgb
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            model.fit(Xtr, ytr)
    probs = {s: model.predict_proba(d[s][0])[:, 1] for s in SPLITS}
    thr = pick_threshold(yva, probs["val"])
    save_result(name, {s: evaluate(d[s][1], probs[s], thr) for s in ["val", "test"]}, t.seconds,
                extra={"seed": seed})


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*eval_set.*")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["all", "logreg", "lightgbm"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = load()

    if a.model in ("all", "logreg"):
        from sklearn.linear_model import LogisticRegression
        run("logreg", lambda y: LogisticRegression(max_iter=2000, C=1.0), d, a.seed)
    if a.model in ("all", "lightgbm"):
        import lightgbm as lgb
        run("lightgbm", lambda y: lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=a.seed, verbose=-1), d, a.seed)


if __name__ == "__main__":
    main()
