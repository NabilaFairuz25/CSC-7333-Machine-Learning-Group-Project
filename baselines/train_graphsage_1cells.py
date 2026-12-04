"""GraphSAGE baseline on the 1-cells (pairwise graph) of the entity combinatorial complex.

CSC 7333 Group 8 -- pairwise-graph baseline for the CCNN.

What the model sees
-------------------
  nodes      = 0-cells   (commit, file, person, review, description)    X0 features
  edges      = 1-cells   (commit-file, author-commit, reviewer-commit,
                          reviewer-file, reviewer-review, description-review)
               via A0 = "0-cells joined by a 1-cell"  (built by cc/build_cc_entity.py)
  PR target  = merged (1) vs closed without merge (0), one per 2-cell

GraphSAGE never passes messages through 2-cells. The 2-cell membership (B02) is only
used at the very end to read out one vector per PR (mean + max pool over the PR's
0-cells), and the PR-level features X2 are concatenated at the head so the baseline
gets the same prediction-time information as the CCNN. Use --x2 none / --layers 0 for
ablations (graph-only / no message passing).

Protocol (matches the CC builder, no extra leakage)
---------------------------------------------------
  train: train complex,  loss on train PRs
  val:   val complex   (train + val PRs), metrics on val PRs   -> early stopping, threshold
  test:  test complex  (all PRs),         metrics on test PRs
X0/X2 are already z-scored with train-complex statistics by the builder.

Usage
-----
  python train_graphsage_1cells.py --cc-dir data/cc/entity_prs-12000_seed-0
  python train_graphsage_1cells.py --cc-dir data/cc/entity_prs-all_seed-0 --seeds 0 1 2
  python train_graphsage_1cells.py --cc-dir ... --x2 none        # graph-only ablation
  python train_graphsage_1cells.py --cc-dir ... --layers 0       # no message passing (MLP)

Outputs (in --out-dir, default baselines/results/<run>/): results.json (per-seed + mean/std), metrics.csv, test_predictions_seed*.csv
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (Linux, macOS, Windows)."""
    try:
        import resource                                   # Linux / macOS
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if platform.system() != "Darwin" else r / 1024 ** 2   # Linux KB, macOS bytes
    except ImportError:                                   # Windows: no `resource` module
        try:
            import psutil
            mi = psutil.Process().memory_info()
            return getattr(mi, "peak_wset", mi.rss) / 2 ** 20
        except ImportError:
            return float("nan")


# ----------------------------------------------------------------------------- data

def to_torch_sparse(m: sp.spmatrix, device) -> torch.Tensor:
    m = sp.coo_matrix(m, dtype=np.float32)
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data), m.shape,
                                   check_invariants=False).coalesce().to(device)


def mean_adjacency(A: sp.spmatrix) -> sp.csr_matrix:
    """Row-normalised adjacency D^-1 A  ->  (A_hat @ H)[v] = mean of v's neighbours."""
    A = sp.csr_matrix(A, dtype=np.float32)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    return sp.diags(inv.astype(np.float32)) @ A


class SplitGraph:
    """One split complex (train / val / test) moved to tensors."""

    def __init__(self, cc: Path, split: str, X0: np.ndarray, X2: np.ndarray, y: np.ndarray, device):
        d = cc / "splits" / split
        c0 = np.load(d / "cell0_ids.npy")
        c2 = np.load(d / "cell2_ids.npy")
        mask = np.load(d / "loss_mask.npy")
        A0 = sp.load_npz(d / "A0_adjacency_0cells.npz")
        B02 = sp.csr_matrix(sp.load_npz(d / "B02_membership_0to2.npz"))     # (n0_split, n2_split)

        target = np.flatnonzero(mask)                                       # local 2-cell index
        memb = sp.coo_matrix(B02[:, target])                                # only PRs we score
        self.n0, self.n_edges, self.n_prs = len(c0), A0.nnz // 2, len(target)
        self.x0 = torch.from_numpy(X0[c0]).to(device)
        self.adj = to_torch_sparse(mean_adjacency(A0), device)
        self.memb_node = torch.from_numpy(memb.row.astype(np.int64)).to(device)   # 0-cell of pair
        self.memb_pr = torch.from_numpy(memb.col.astype(np.int64)).to(device)     # PR of pair
        sizes = np.bincount(memb.col, minlength=len(target)).astype(np.float32)
        self.pr_size = torch.from_numpy(np.maximum(sizes, 1)).to(device)
        self.x2 = torch.from_numpy(X2[c2[target]]).to(device)
        self.y = torch.from_numpy(y[c2[target]].astype(np.float32)).to(device)
        self.global_pr = c2[target]                                          # = cell2_id


# ----------------------------------------------------------------------------- model

class SAGELayer(nn.Module):
    """GraphSAGE-mean (Hamilton et al., 2017): h' = W_self h + W_neigh mean_{u in N(v)} h_u."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.lin_self = nn.Linear(dim, dim)
        self.lin_neigh = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h, adj):
        out = self.lin_self(h) + self.lin_neigh(torch.sparse.mm(adj, h))
        out = F.dropout(F.relu(self.norm(out)), self.dropout, self.training)
        return h + out                                                       # residual


class GraphSAGEPR(nn.Module):
    def __init__(self, d0: int, d2: int, hidden: int, layers: int, dropout: float,
                 readout: str, use_x2: bool):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d0, hidden), nn.ReLU())
        self.convs = nn.ModuleList(SAGELayer(hidden, dropout) for _ in range(layers))
        self.readout, self.use_x2 = readout, use_x2
        d_head = hidden * (2 if readout == "meanmax" else 1)
        if use_x2:
            self.x2_mlp = nn.Sequential(nn.Linear(d2, hidden), nn.ReLU())
            d_head += hidden
        self.head = nn.Sequential(nn.Linear(d_head, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, g: SplitGraph):
        h = self.inp(g.x0)
        for conv in self.convs:
            h = conv(h, g.adj)
        hm = h[g.memb_node]                                                   # (pairs, hidden)
        idx = g.memb_pr.unsqueeze(1).expand_as(hm)
        mean = torch.zeros(g.n_prs, h.shape[1], device=h.device).index_add_(0, g.memb_pr, hm)
        parts = [mean / g.pr_size.unsqueeze(1)]
        if self.readout == "meanmax":
            mx = torch.full((g.n_prs, h.shape[1]), -1e9, device=h.device)
            parts.append(mx.scatter_reduce(0, idx, hm, reduce="amax", include_self=False))
        if self.use_x2:
            parts.append(self.x2_mlp(g.x2))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


# ----------------------------------------------------------------------------- metrics

def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def best_threshold(y, p) -> float:
    """Threshold on P(merged) that maximises macro-F1 (fit on validation only)."""
    grid = np.unique(np.quantile(p, np.linspace(0.005, 0.995, 199)))
    scores = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "auroc": roc_auc_score(y, p),
        "ap_merged": average_precision_score(y, p),
        "ap_closed": average_precision_score(1 - y, 1 - p),     # minority class (~10%)
        "macro_f1": float(f1.mean()),
        "precision_closed": pr[0], "recall_closed": rc[0], "f1_closed": f1[0],
        "precision_merged": pr[1], "recall_merged": rc[1], "f1_merged": f1[1],
        "brier": brier_score_loss(y, p), "ece": ece(y, p),
        "threshold": thr, "n": int(len(y)), "closed_rate": float(1 - y.mean()),
    }


@torch.no_grad()
def predict(model, g) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(g)).cpu().numpy()


# ----------------------------------------------------------------------------- run

def run_seed(seed, args, graphs, d0, d2, device) -> tuple[dict, pd.DataFrame]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, te = graphs["train"], graphs["val"], graphs["test"]
    model = GraphSAGEPR(d0, d2, args.hidden, args.layers, args.dropout, args.readout,
                        args.x2 == "all").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    w = torch.ones_like(tr.y)
    if args.class_weight == "balanced":            # up-weight the closed (minority) class
        pos = tr.y.mean()
        w = torch.where(tr.y > 0, 0.5 / pos, 0.5 / (1 - pos))

    yv = va.y.cpu().numpy()
    best, best_state, best_ep, bad, hist = -np.inf, None, 0, 0, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        opt.zero_grad()
        loss_t = F.binary_cross_entropy_with_logits(model(tr), tr.y, weight=w)
        loss_t.backward()
        opt.step()
        loss = loss_t.item()
        if ep % args.eval_every == 0 or ep == args.epochs:
            pv = predict(model, va)
            score = (roc_auc_score(yv, pv) if args.select == "auroc"
                     else average_precision_score(1 - yv, 1 - pv))
            hist.append({"epoch": ep, "loss": float(loss), "val_" + args.select: score,
                         "sec_per_epoch": time.time() - t_ep})
            if score > best + 1e-5:
                best, best_ep, bad = score, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += args.eval_every
            if ep % (args.eval_every * 10) == 0:
                log(f"seed {seed} ep {ep:4d} loss {float(loss):.4f} val {args.select} {score:.4f} "
                    f"(best {best:.4f} @ {best_ep})")
            if bad >= args.patience:
                break
    train_sec = time.time() - t_train
    model.load_state_dict(best_state)

    pv, pt = predict(model, va), predict(model, te)
    thr = best_threshold(yv, pv)
    yt = te.y.cpu().numpy()
    res = {
        "seed": seed, "best_epoch": best_ep, "epochs_run": ep, "train_seconds": train_sec,
        "sec_per_epoch": train_sec / ep,
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if device.type == "cuda" else None,
        "peak_rss_mb": peak_rss_mb(),
        "n_params": sum(p.numel() for p in model.parameters()),
        "val": metrics(yv, pv, thr), "test": metrics(yt, pt, thr), "history": hist,
    }
    pred = pd.DataFrame({"cell2_id": te.global_pr, "y": yt.astype(int), "p_merged": pt})
    return res, pred


def write_outputs(out: Path, runs: list, args, device, graphs) -> dict:
    """Write metrics.csv + results.json for the seeds finished so far; return the summary."""
    rows = [{"seed": r["seed"], "split": s, **r[s]} for r in runs for s in ["val", "test"]]
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    num = [c for c in df.columns if c not in {"seed", "split"}]
    summary = {s: {k: {"mean": float(df[df.split == s][k].mean()),
                       "std": float(df[df.split == s][k].std(ddof=1)) if len(runs) > 1 else 0.0}
                   for k in num} for s in ["val", "test"]}
    cost = {k: float(np.mean([r[k] for r in runs])) for k in ["train_seconds", "sec_per_epoch", "peak_rss_mb"]}
    if runs[0]["peak_gpu_mb"]:
        cost["peak_gpu_mb"] = float(np.mean([r["peak_gpu_mb"] for r in runs]))
    result = {"model": "GraphSAGE (mean aggr.) on 0-cells + 1-cells", "args": vars(args),
              "device": str(device), "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
              "graph": {s: {"nodes": g.n0, "edges": g.n_edges, "scored_prs": g.n_prs} for s, g in graphs.items()},
              "n_params": runs[0]["n_params"], "seeds_done": [r["seed"] for r in runs],
              "cost": cost, "summary": summary, "runs": runs}
    (out / "results.json").write_text(json.dumps(result, indent=2, default=float))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cc-dir", required=True, help="output folder of cc/build_cc_entity.py")
    ap.add_argument("--out-dir", default=None, help="default: baselines/results/graphsage_<cc name>_<flags>")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2, help="GraphSAGE layers (0 = no message passing)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--readout", choices=["mean", "meanmax"], default="meanmax")
    ap.add_argument("--x2", choices=["all", "none"], default="all",
                    help="concatenate PR-level features X2 at the head (same inputs as the CCNN)")
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=300, help="full-batch: 1 step per epoch")
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--select", choices=["auroc", "ap_closed"], default="auroc",
                    help="validation metric for early stopping")
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--device", default="auto", help="auto (= cuda if available, else cpu) | cpu | cuda | mps. mps (Apple GPU) is opt-in: its sparse-matrix support is incomplete")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    cc = Path(args.cc_dir)
    tag = f"L{args.layers}_h{args.hidden}_{args.readout}_x2-{args.x2}_cw-{args.class_weight}"
    out = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "results" / f"graphsage_{cc.name}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"device={device} torch={torch.__version__} threads={torch.get_num_threads()} cc={cc}")

    X0 = pd.read_parquet(cc / "X0_features_0cells.parquet").drop(columns="cell0_id").to_numpy(np.float32)
    X2 = pd.read_parquet(cc / "X2_features_2cells.parquet").drop(columns="cell2_id").to_numpy(np.float32)
    y = pd.read_parquet(cc / "cells_2.parquet").sort_values("cell2_id").label.to_numpy()
    graphs = {s: SplitGraph(cc, s, X0, X2, y, device) for s in ["train", "val", "test"]}
    for s, g in graphs.items():
        log(f"{s:5s}: {g.n0:,} nodes (0-cells), {g.n_edges:,} edges (1-cells), "
            f"{g.n_prs:,} scored PRs, closed rate {1 - g.y.mean().item():.3f}")
    log(f"features: X0={X0.shape[1]} per 0-cell, X2={X2.shape[1]} per PR | peak RSS {peak_rss_mb():,.0f} MB")

    runs, preds = [], []
    for seed in args.seeds:
        res, pred = run_seed(seed, args, graphs, X0.shape[1], X2.shape[1], device)
        runs.append(res)
        pred.to_csv(out / f"test_predictions_seed{seed}.csv", index=False)
        t = res["test"]
        log(f"seed {seed}: best ep {res['best_epoch']} | test AUROC {t['auroc']:.4f} "
            f"AP(closed) {t['ap_closed']:.4f} macroF1 {t['macro_f1']:.4f} Brier {t['brier']:.4f} | "
            f"{res['train_seconds']:.0f}s, {res['sec_per_epoch']:.2f}s/epoch, "
            f"peak RSS {res['peak_rss_mb']:,.0f} MB"
            + (f", peak GPU {res['peak_gpu_mb']:,.0f} MB" if res["peak_gpu_mb"] else ""))
        summary = write_outputs(out, runs, args, device, graphs)   # after every seed: safe if Colab disconnects

    t = summary["test"]
    log("TEST (mean ± std over seeds): " + " | ".join(
        f"{k} {t[k]['mean']:.4f}±{t[k]['std']:.4f}" for k in ["auroc", "ap_closed", "ap_merged", "macro_f1", "brier"]))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
