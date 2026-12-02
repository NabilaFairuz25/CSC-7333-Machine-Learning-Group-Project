"""Shared helpers: data paths, bot detection, metrics, timing/memory, sparse I/O."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ---------------------------------------------------------------- paths
def find_data_dir(arg: str | None = None) -> Path:
    """Folder holding pr_features.parquet (team repo uses data/, pipeline uses data/processed/)."""
    if arg:
        return Path(arg)
    for cand in [Path("data"), Path("data/processed")]:
        if (cand / "pr_features.parquet").exists():
            return cand
    sys.exit("Could not find pr_features.parquet in data/ or data/processed/. "
             "Run from the repo folder or pass --data-dir.")


CC_DIR = Path("cc_data")          # output of 05_build_cc.py
RESULTS_DIR = Path("results")
SPLITS = ["train", "val", "test"]

# ---------------------------------------------------------------- bots
KNOWN_BOT_LOGINS = {
    "copilot", "copilot-swe-agent", "copilot-pull-request-reviewer", "devin-ai-integration",
    "cursor", "cursoragent", "claude", "codex", "chatgpt-codex-connector", "openai-codex",
    "google-labs-jules", "jules", "coderabbitai", "github-actions", "dependabot", "renovate",
    "sourcery-ai", "gemini-code-assist", "greptile-apps", "ellipsis-dev", "sonarqubecloud",
    "sonarcloud", "codecov", "vercel", "netlify", "changeset-bot", "mergify", "korbit-ai",
    "qodo-merge-pro", "graphite-app", "cubic-dev-ai", "deepsource-autofix", "codeant-ai",
    "amazon-q-developer", "web-flow", "github",
}


def is_bot(login) -> bool:
    if login is None or (isinstance(login, float) and np.isnan(login)):
        return True
    s = str(login).strip().lower()
    return s == "" or s.endswith("[bot]") or s in KNOWN_BOT_LOGINS


# ---------------------------------------------------------------- sparse I/O
def save_sparse(path: Path, m: sp.spmatrix) -> None:
    sp.save_npz(path, m.tocsr().astype(np.float32))


def load_sparse(path: Path) -> sp.csr_matrix:
    return sp.load_npz(path).tocsr()


def to_torch_sparse(m: sp.spmatrix):
    import torch
    torch.sparse.check_sparse_tensor_invariants.disable()   # silence the per-tensor warning
    m = m.tocoo()
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    val = torch.from_numpy(m.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, m.shape).coalesce()


def get_device(name=None):
    import torch
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(g: dict, device):
    """Move every tensor in a data dict to the device."""
    import torch
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in g.items()}


# ---------------------------------------------------------------- metrics
def ece_score(y, p, n_bins=10) -> float:
    """Expected calibration error with equal-width bins on P(merged)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def pick_threshold(y_val, p_val) -> float:
    """Threshold on P(merged) that maximizes macro-F1 on the validation set."""
    from sklearn.metrics import f1_score
    best_t, best_f = 0.5, -1
    for t in np.unique(np.quantile(p_val, np.linspace(0.01, 0.99, 99))):
        f = f1_score(y_val, (p_val >= t).astype(int), average="macro", zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def evaluate(y, p, threshold) -> dict:
    """All metrics from the abstract. Label 1 = merged, 0 = closed without merge.

    Because ~90% of PRs are merged, precision/recall/F1 are reported for the
    closed (minority) class, plus macro-F1. AP is given for both classes.
    """
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p >= threshold).astype(int)
    out = {"n": int(len(y)), "merge_rate": float(y.mean()), "threshold": threshold}
    two_classes = len(np.unique(y)) == 2
    out["auroc"] = float(roc_auc_score(y, p)) if two_classes else float("nan")
    out["ap_merged"] = float(average_precision_score(y, p)) if two_classes else float("nan")
    out["ap_closed"] = float(average_precision_score(1 - y, 1 - p)) if two_classes else float("nan")
    out["precision_closed"] = float(precision_score(1 - y, 1 - pred, zero_division=0))
    out["recall_closed"] = float(recall_score(1 - y, 1 - pred, zero_division=0))
    out["f1_closed"] = float(f1_score(1 - y, 1 - pred, zero_division=0))
    out["f1_merged"] = float(f1_score(y, pred, zero_division=0))
    out["f1_macro"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out["brier"] = float(brier_score_loss(y, p))
    out["ece"] = ece_score(y, p)
    return out


def peak_memory_mb() -> float:
    """Peak memory of this process in MB (Windows: psutil peak working set; Linux/macOS: ru_maxrss)."""
    try:
        if sys.platform == "win32":
            import psutil
            return psutil.Process().memory_info().peak_wset / 1024 / 1024
        import resource   # not available on Windows
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if sys.platform != "darwin" else r / 1024 / 1024
    except Exception:
        return float("nan")


def save_result(model: str, split_metrics: dict, train_seconds: float, extra: dict | None = None):
    RESULTS_DIR.mkdir(exist_ok=True)
    rec = {"model": model, "train_seconds": round(train_seconds, 2),
           "peak_memory_mb": round(peak_memory_mb(), 1), **(extra or {})}
    try:
        import torch
        if torch.cuda.is_available():
            rec["gpu_peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    except ImportError:
        pass
    for split, m in split_metrics.items():
        for k, v in m.items():
            rec[f"{split}_{k}"] = v
    seed = (extra or {}).get("seed", 0)
    (RESULTS_DIR / f"{model}__seed{seed}.json").write_text(json.dumps(rec, indent=2))
    t = split_metrics.get("test", {})
    print(f"[{model}] test AUROC={t.get('auroc', float('nan')):.3f} AP(closed)={t.get('ap_closed', float('nan')):.3f} "
          f"F1(closed)={t.get('f1_closed', float('nan')):.3f} macroF1={t.get('f1_macro', float('nan')):.3f} "
          f"ECE={t.get('ece', float('nan')):.3f} time={train_seconds:.1f}s mem={rec['peak_memory_mb']}MB")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
