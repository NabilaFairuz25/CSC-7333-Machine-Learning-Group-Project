"""Step 8: attention-based combinatorial complex neural network (TopoModelX HMC) + ablations.

Model: two Higher-Order Attention (HOA) layers from TopoModelX (HMC), the same layer family
HAID uses, with 32 hidden and 64 output channels per rank (HAID's configuration). Messages
pass within ranks (A0, A1, A2) and across ranks (B1, B2). Each PR is a 0-cell; the merge
probability is predicted for that 0-cell. Trained with binary cross-entropy on merged / closed.

Variants (HAID Table IV style ablations):
  full      : full CC; read-out = the PR 0-cell's output + mean output of the 2-cells that
              contain the PR (C1, C2, C5, C6)                               -> "ccnn"
  rank0     : full CC; read-out = the PR 0-cell's output only               -> "ccnn_rank0_readout"
  no2cells  : 2-cells removed (no B2, no A2), message passing on ranks 0-1 only;
              read-out = the PR 0-cell's output                             -> "ccnn_no_2cells"

Training is full-batch on the training complex; validation/test use their own complexes
(the layers are inductive). Early stopping on validation loss.

Usage:
    python 08_ccnn.py                       # all three variants
    python 08_ccnn.py --variant full --epochs 300 --seed 1
"""
import argparse
import copy
import warnings

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

import hoa_sparse  # noqa: F401  memory-safe patch, must come before HMC import
from topomodelx.nn.combinatorial.hmc import HMC

from common import (CC_DIR, SPLITS, Timer, evaluate, get_device, load_sparse, pick_threshold,
                    save_result, to_device, to_torch_sparse)



def load_split(split, drop_2cells=False):
    d = CC_DIR / split
    X0, X1, X2 = (torch.from_numpy(np.load(d / f"{n}.npy")) for n in ["X0", "X1", "X2"])
    mats = {n: load_sparse(d / f"{n}.npz") for n in ["B1", "B2", "A0", "A1", "A2", "M"]}
    if drop_2cells:   # remove rank-2 structure entirely
        mats["B2"] = sp.csr_matrix(mats["B2"].shape, dtype=np.float32)
        mats["A2"] = sp.csr_matrix(mats["A2"].shape, dtype=np.float32)
    pr_node = np.load(d / "pr_node.npy")
    Mp = mats["M"].tocsr()[pr_node]                                # PRs x 2-cells containing the PR
    deg = np.asarray(Mp.sum(axis=1)).ravel()
    pool2 = (sp.diags(1.0 / np.maximum(deg, 1)) @ Mp).tocsr()      # row-mean over those 2-cells
    return {
        "x0": X0, "x1": X1, "x2": X2,
        "A0": to_torch_sparse(mats["A0"]), "A1": to_torch_sparse(mats["A1"]),
        "A2": to_torch_sparse(mats["A2"]), "B1": to_torch_sparse(mats["B1"]),
        "B2": to_torch_sparse(mats["B2"]), "pool2": to_torch_sparse(pool2),
        "pr_node": torch.from_numpy(pr_node).long(),
        "y": torch.from_numpy(np.load(d / "y.npy")).float(),
    }


class CCNN(nn.Module):
    def __init__(self, d0, d1, d2, variant, hidden=32, out=64, dropout=0.2):
        super().__init__()
        self.variant = variant
        self.hmc = HMC([
            [[d0, d1, d2], [hidden] * 3, [hidden] * 3],
            [[hidden] * 3, [hidden] * 3, [out] * 3],
        ])
        head_in = 2 * out if variant == "full" else out
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, out), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(out, 1))

    def forward(self, g):
        h0, h1, h2 = self.hmc(g["x0"], g["x1"], g["x2"], g["A0"], g["A1"], g["A2"], g["B1"], g["B2"])
        z = h0[g["pr_node"]]                       # the PR 0-cell (its features include the PR table)
        if self.variant == "full":
            z = torch.cat([z, torch.sparse.mm(g["pool2"], h2)], dim=1)
        return self.head(z).squeeze(1)


def train_variant(variant, args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    drop = variant == "no2cells"
    data = {s: load_split(s, drop_2cells=drop) for s in SPLITS}
    device = get_device(args.device)
    data = {s: to_device(data[s], device) for s in SPLITS}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tr = data["train"]
    model = CCNN(tr["x0"].shape[1], tr["x1"].shape[1], tr["x2"].shape[1],
                 variant, hidden=args.hidden, out=args.out, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best, best_state, bad = float("inf"), None, 0
    with Timer() as t:
        for epoch in range(args.epochs):
            model.train(); opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(tr), tr["y"])
            loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(model(data["val"]), data["val"]["y"]).item()
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if epoch % 10 == 0:
                print(f"  [{variant}] epoch {epoch:3d} train_loss={loss.item():.4f} val_loss={vl:.4f}")
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = {s: torch.sigmoid(model(data[s])).cpu().numpy() for s in SPLITS}
    ys = {s: data[s]["y"].cpu().numpy() for s in SPLITS}
    thr = pick_threshold(ys["val"], probs["val"])
    name = {"full": "ccnn", "rank0": "ccnn_rank0_readout", "no2cells": "ccnn_no_2cells"}[variant]
    save_result(name, {s: evaluate(ys[s], probs[s], thr) for s in ["val", "test"]}, t.seconds,
                extra={"epochs_run": epoch + 1, "seed": args.seed,
                       "n_params": sum(p.numel() for p in model.parameters())})
    np.save(CC_DIR / "test" / f"probs_{name}.npy", probs["test"])


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--variant", choices=["all", "full", "rank0", "no2cells"], default="all")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)          # HAID
    ap.add_argument("--weight-decay", type=float, default=1e-5)  # HAID
    ap.add_argument("--hidden", type=int, default=32)           # HAID
    ap.add_argument("--out", type=int, default=64)              # HAID
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    variants = ["full", "rank0", "no2cells"] if args.variant == "all" else [args.variant]
    for v in variants:
        train_variant(v, args)


if __name__ == "__main__":
    main()
