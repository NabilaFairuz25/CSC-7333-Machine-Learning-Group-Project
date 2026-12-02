"""Step 7: graph baselines (GraphSAGE, GAT, HGNN) with PyTorch Geometric.

All three use the same PRs, splits, entities and features as the CC (from cc_data/), so the
only difference from the CCNN is how the relations are represented:

  GraphSAGE / GAT : ordinary graph = the 0/1-cell part of the CC. Nodes = 0-cells (PR,
                    commit, file, review, person, comment, repository); edges = 1-cells.
                    Prediction is made on PR nodes (their features include the PR table).
  HGNN            : hypergraph. Nodes = 0-cells; each 2-cell (C1-C6) is a hyperedge over its
                    three 0-cells, without the 1-cells. Prediction is made on PR nodes.

Training is full-batch on the training graph; val/test graphs are separate (inductive),
matching the CC leakage rule.

Usage:
    python 07_graph_baselines.py                  # all three
    python 07_graph_baselines.py --model gat
"""
import argparse
import copy
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (CC_DIR, SPLITS, Timer, evaluate, get_device, load_sparse, pick_threshold,
                    save_result, to_device)


def load_split(split):
    d = CC_DIR / split
    X0 = torch.from_numpy(np.load(d / "X0.npy"))
    pr_node = torch.from_numpy(np.load(d / "pr_node.npy")).long()
    y = torch.from_numpy(np.load(d / "y.npy")).float()
    c1 = pd.read_parquet(d / "cells1.parquet", columns=["u", "v"])
    u, v = c1["u"].to_numpy(), c1["v"].to_numpy()
    ei = torch.from_numpy(np.stack([np.concatenate([u, v]), np.concatenate([v, u])])).long()
    M = load_sparse(d / "M.npz").tocoo()                      # 0-cells x 2-cells
    hei = torch.from_numpy(np.stack([M.row, M.col])).long()
    graph = {"x": X0, "edge_index": ei, "pr_nodes": pr_node, "y": y}
    hyper = {"x": X0, "hyperedge_index": hei, "pr_nodes": pr_node, "y": y}
    return graph, hyper


class SAGE(nn.Module):
    def __init__(self, d_in, h=64, dropout=0.2):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.c1, self.c2 = SAGEConv(d_in, h), SAGEConv(h, h)
        self.head = nn.Linear(h, 1); self.dp = dropout

    def forward(self, g):
        x = F.relu(self.c1(g["x"], g["edge_index"]))
        x = F.dropout(x, self.dp, self.training)
        x = F.relu(self.c2(x, g["edge_index"]))
        return self.head(x[g["pr_nodes"]]).squeeze(1)


class GAT(nn.Module):
    def __init__(self, d_in, h=64, heads=4, dropout=0.2):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.c1 = GATConv(d_in, h // heads, heads=heads, dropout=dropout)
        self.c2 = GATConv(h, h // heads, heads=heads, dropout=dropout)
        self.head = nn.Linear(h, 1); self.dp = dropout

    def forward(self, g):
        x = F.elu(self.c1(g["x"], g["edge_index"]))
        x = F.dropout(x, self.dp, self.training)
        x = F.elu(self.c2(x, g["edge_index"]))
        return self.head(x[g["pr_nodes"]]).squeeze(1)


class HGNN(nn.Module):
    def __init__(self, d_in, h=64, dropout=0.2):
        super().__init__()
        from torch_geometric.nn import HypergraphConv
        self.c1, self.c2 = HypergraphConv(d_in, h), HypergraphConv(h, h)
        self.head = nn.Linear(h, 1); self.dp = dropout

    def forward(self, g):
        x = F.relu(self.c1(g["x"], g["hyperedge_index"]))
        x = F.dropout(x, self.dp, self.training)
        x = F.relu(self.c2(x, g["hyperedge_index"]))
        return self.head(x[g["pr_nodes"]]).squeeze(1)


def fit(name, make, data, args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = get_device(args.device)
    data = {s: to_device(data[s], device) for s in SPLITS}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = make().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tr, va = data["train"], data["val"]
    best, state, bad = float("inf"), None, 0
    with Timer() as t:
        for epoch in range(args.epochs):
            model.train(); opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(tr), tr["y"])
            loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(model(va), va["y"]).item()
            if vl < best - 1e-4:
                best, state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        probs = {s: torch.sigmoid(model(data[s])).cpu().numpy() for s in SPLITS}
    ys = {s: data[s]["y"].cpu().numpy() for s in SPLITS}
    thr = pick_threshold(ys["val"], probs["val"])
    save_result(name, {s: evaluate(ys[s], probs[s], thr) for s in ["val", "test"]}, t.seconds,
                extra={"epochs_run": epoch + 1, "seed": args.seed,
                       "n_params": sum(p.numel() for p in model.parameters())})


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--model", choices=["all", "graphsage", "gat", "hgnn"], default="all")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    loaded = {s: load_split(s) for s in SPLITS}
    graphs = {s: loaded[s][0] for s in SPLITS}
    hypers = {s: loaded[s][1] for s in SPLITS}
    d_g = graphs["train"]["x"].shape[1]

    if args.model in ("all", "graphsage"):
        fit("graphsage", lambda: SAGE(d_g, args.hidden), graphs, args)
    if args.model in ("all", "gat"):
        fit("gat", lambda: GAT(d_g, args.hidden), graphs, args)
    if args.model in ("all", "hgnn"):
        fit("hgnn", lambda: HGNN(d_g, args.hidden), hypers, args)


if __name__ == "__main__":
    main()
