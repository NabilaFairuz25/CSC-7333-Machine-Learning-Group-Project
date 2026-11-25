"""Build the column-based (HAID-literal) combinatorial complex for AIDev.

This mirrors HAID (Avdalovic et al.) one-to-one:

  HAID                              here
  ------------------------------    ------------------------------------------
  0-cell: sensor/actuator tag       one PR feature column (pr_features.parquet)
  sensor (continuous) / actuator    continuous column / discrete (0-1) column
    (discrete)
  1-cell: link between two tags     link between two columns, built with HAID's
                                    automatic regime: each column keeps its top-k
                                    most similar columns (cosine of standardized
                                    train columns >= min-sim) as incoming edges
  2-cell: PLC zone (fixed map)      column group by source table (agent, text,
                                    timing, first review, commits, files,
                                    timeline), fixed like a PLC map
  one sample = one timestamp        one sample = one PR (a row)

  One small fixed complex; every PR is a cochain tuple on it:
    H0[pr]  value of each 0-cell                       (n_prs, n0)
    H1[pr]  endpoint values of each 1-cell (src, dst)   (n_prs, n1, 2)
    H2[pr]  per zone: mean/std of continuous members,
            median/range of discrete members            (n_prs, n2, 4)

  B1, B2 (containment), A0 (joined by a 1-cell), A1 (same zone),
  A2 (zones sharing a 0-cell; empty, since zones partition the columns) and
  A2_link (zones joined by a cross-zone 1-cell).

Leakage: inputs are pre-cutoff features only; edges and scalers are fit on the
train split only. Constant train columns are dropped (as HAID drops constant
WADI tags).

Usage:
  python cc/build_cc_column.py                  # same ~12k PRs as the entity build
  python cc/build_cc_column.py --max-prs all    # every PR (small complex, cheap)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (NON_FEATURES, VALUE_FILES, apply_scaler, binary, containment, fit_scaler,
                    frame, log, offdiag_binary, sample_prs, save_matrix)

CATEGORICAL = {"agent": None, "first_review_state": ["APPROVED", "CHANGES_REQUESTED", "COMMENTED"]}
NO_LOG = {"cutoff_hour_utc", "cutoff_dayofweek", "frac_test_file_rows"}

# zone -> rule mapping a column name to the zone (README_dataset.md column groups)
ZONE_RULES = [
    ("agent", lambda c: c.startswith("agent=")),
    ("first_review", lambda c: c.startswith("first_review") or c in {
        "n_bot_reviews_pre_cutoff", "n_first_review_comments", "n_first_review_commented_files"}),
    ("text", lambda c: c.startswith(("title_", "body_"))),
    ("timing", lambda c: c in {"hours_to_first_review", "cutoff_hour_utc", "cutoff_dayofweek"}),
    ("commits", lambda c: c.startswith(("n_commit", "commit_stats"))),
    ("files", lambda c: c.startswith(("n_files", "file_", "n_file_", "frac_test"))),
    ("timeline", lambda c: c.startswith("n_tl_")),
]
ZONES = [z for z, _ in ZONE_RULES]


def columns_table(pf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw value table (one column per 0-cell) + its metadata (zone, kind)."""
    vals = {}
    for col in pf.columns:
        if col in NON_FEATURES:
            continue
        if col in CATEGORICAL:
            levels = CATEGORICAL[col] or sorted(pf[col].dropna().unique())
            for lv in levels:
                vals[f"{col}={lv}"] = (pf[col] == lv).astype(float).to_numpy()
            continue
        v = pf[col].astype(float).fillna(0).to_numpy()
        vals[col] = v
    X = pd.DataFrame(vals)
    meta = []
    for c in X.columns:
        zone = next((z for z, rule in ZONE_RULES if rule(c)), None)
        assert zone is not None, f"column {c} has no zone"
        discrete = bool(set(np.unique(X[c])) <= {0.0, 1.0})
        meta.append({"name": c, "zone": zone, "kind": "discrete" if discrete else "continuous"})
    return X, pd.DataFrame(meta)


def automatic_edges(Z: np.ndarray, k: int, min_sim: float):
    """HAID automatic regime: cosine similarity of standardized column vectors (train
    rows); each column keeps its top-k neighbours with similarity >= min_sim as
    incoming edges i -> j."""
    S = np.corrcoef(Z, rowvar=False)
    np.fill_diagonal(S, -np.inf)
    edges = []
    for j in range(S.shape[0]):
        order = np.argsort(-S[:, j])[:k]
        edges += [(int(i), j, float(S[i, j]), "automatic") for i in order if S[i, j] >= min_sim]
    np.fill_diagonal(S, 0.0)
    return pd.DataFrame(edges, columns=["src", "dst", "similarity", "regime"]), S


def zone_completion_edges(ev: pd.DataFrame, S: np.ndarray, zone: np.ndarray) -> pd.DataFrame:
    """A zone with no internal 1-cell gets no 1-cochain signal through B2 (e.g. the
    agent zone: its one-hot levels are mutually exclusive, so similarity < 0). Link
    each member of such a zone to its most related member by |similarity|."""
    internal = {zone[a] for a, b in zip(ev.src, ev.dst) if zone[a] == zone[b]}
    extra = []
    for z in sorted(set(zone) - internal):
        members = np.flatnonzero(zone == z)
        for j in members:
            others = members[members != j]
            i = others[np.argmax(np.abs(S[others, j]))]
            extra.append((int(i), int(j), float(S[i, j]), "zone_completion"))
    return pd.DataFrame(extra, columns=["src", "dst", "similarity", "regime"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None, help="default: data/cc/column_<run-name>")
    ap.add_argument("--max-prs", default="12000", help="integer budget, or 'all'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=15, help="top-k neighbours per column (HAID: 15)")
    ap.add_argument("--min-sim", type=float, default=0.3, help="minimum cosine similarity (HAID: 0.3)")
    ap.add_argument("--no-zone-completion", action="store_true",
                    help="pure HAID edges only; zones without internal links stay unlinked")
    args = ap.parse_args()

    data = Path(args.data_dir)
    out = Path(args.out_dir) if args.out_dir else data / "cc" / f"column_prs-{args.max_prs}_seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    pf = pd.read_parquet(data / "pr_features.parquet")
    prs = sample_prs(pf, args.max_prs, args.seed).sort_values(["cutoff_ts", "pr_id"]).reset_index(drop=True)
    log(f"sampled {len(prs):,} PRs from {prs.repo_id.nunique():,} repos "
        f"(merge rate {prs.label.mean():.3f}; split {prs.split_time.value_counts().to_dict()})")
    train = np.flatnonzero((prs.split_time == "train").to_numpy())

    # ---- 0-cells: feature columns; drop columns constant on train
    raw, meta = columns_table(prs)
    const = [c for c in raw.columns if np.ptp(raw[c].to_numpy()[train]) == 0]
    raw, meta = raw.drop(columns=const), meta[~meta.name.isin(const)].reset_index(drop=True)
    meta["cell0_id"] = np.arange(len(meta))
    names0 = meta.name.tolist()
    n0 = len(names0)

    # values: log1p heavy-tailed counts, then z-score continuous columns on train
    V = raw.to_numpy(np.float64, copy=True)
    cont = [i for i, k in enumerate(meta.kind) if k == "continuous"]
    for i in cont:
        if names0[i] not in NO_LOG:
            V[:, i] = np.log1p(np.clip(V[:, i], 0, None))
    mu, sd = fit_scaler(V, train, cont)
    V = apply_scaler(V, cont, mu, sd)

    # ---- 2-cells: fixed zone map
    zones = [z for z in ZONES if (meta.zone == z).any()]
    meta["cell2_id"] = meta.zone.map({z: i for i, z in enumerate(zones)})
    n2 = len(zones)
    B02 = sp.csr_matrix((np.ones(n0, np.float32), (meta.cell0_id, meta.cell2_id)), shape=(n0, n2))
    zone_sizes = meta.zone.value_counts().reindex(zones)
    assert zone_sizes.min() >= 3, f"a zone has < 3 0-cells and could equal a 1-cell: {zone_sizes.to_dict()}"

    # ---- 1-cells: HAID automatic regime on train rows; one cell per SET {i, j}
    Z = V[train] - V[train].mean(axis=0)
    Z /= Z.std(axis=0)
    ev, S = automatic_edges(Z, args.k, args.min_sim)
    if not args.no_zone_completion:
        ev = pd.concat([ev, zone_completion_edges(ev, S, meta.zone.to_numpy())], ignore_index=True)
    ev["a"], ev["b"] = np.minimum(ev.src, ev.dst), np.maximum(ev.src, ev.dst)
    cells1 = ev.sort_values(["a", "b", "regime"]).groupby(["a", "b"], as_index=False).agg(
        src=("src", "first"), dst=("dst", "first"), similarity=("similarity", "first"),
        regime=("regime", "first"), n_directions=("src", "size"))
    cells1["bidirectional"] = cells1.n_directions == 2
    cells1 = cells1.drop(columns=["a", "b", "n_directions"])
    cells1["cell1_id"] = np.arange(len(cells1))
    cells1["src_name"] = [names0[i] for i in cells1.src]
    cells1["dst_name"] = [names0[i] for i in cells1.dst]
    zsrc, zdst = meta.zone.to_numpy()[cells1.src], meta.zone.to_numpy()[cells1.dst]
    cells1["zone"] = np.where(zsrc == zdst, zsrc, "cross-zone")
    n1 = len(cells1)
    log(f"cells: n0={n0} n1={n1} n2={n2} (dropped constant: {const})")

    # ---- matrices
    r = np.concatenate([cells1.src, cells1.dst])
    c = np.concatenate([cells1.cell1_id] * 2)
    B1s = sp.csr_matrix((np.concatenate([-np.ones(n1), np.ones(n1)]).astype(np.float32), (r, c)),
                        shape=(n0, n1))
    B1 = binary(B1s)
    B2 = containment(B1, B02)
    A0 = offdiag_binary(B1 @ B1.T)
    A1 = offdiag_binary(B2 @ B2.T)
    A2 = offdiag_binary(B02.T @ B02)
    A2_link = offdiag_binary(B02.T @ A0 @ B02)
    mats = {"B1": B1, "B1_signed": B1s, "B2": B2, "B02": B02, "A0": A0, "A1": A1, "A2": A2, "A2_link": A2_link}
    log("nnz " + " ".join(f"{k}={v.nnz}" for k, v in mats.items()))

    # ---- cochains per PR (HAID Sec. III-C defaults)
    H0 = V.astype(np.float32)
    H1 = np.stack([H0[:, cells1.src.to_numpy()], H0[:, cells1.dst.to_numpy()]], axis=2)
    H2 = np.zeros((len(prs), n2, 4), np.float32)
    for z_id, z in enumerate(zones):
        cm = meta[(meta.zone == z) & (meta.kind == "continuous")].cell0_id.to_numpy()
        dm = meta[(meta.zone == z) & (meta.kind == "discrete")].cell0_id.to_numpy()
        if len(cm):
            H2[:, z_id, 0], H2[:, z_id, 1] = H0[:, cm].mean(1), H0[:, cm].std(1)
        if len(dm):
            H2[:, z_id, 2], H2[:, z_id, 3] = np.median(H0[:, dm], 1), np.ptp(H0[:, dm], 1)
    stats2 = ["mean", "std", "median", "range"]

    # ---- validity checks
    checks = {"zone_sizes": zone_sizes.to_dict(),
              "internal_1cells_per_zone": cells1.zone.value_counts().to_dict()}
    assert (np.asarray(B1.sum(axis=0)).ravel() == 2).all()
    pairs = np.sort(cells1[["src", "dst"]].to_numpy(), axis=1)
    assert len(np.unique(pairs, axis=0)) == n1, "duplicate 1-cell sets"
    assert not np.isnan(H0).any() and not np.isnan(H2).any()
    from toponetx.classes import CombinatorialComplex
    cc = CombinatorialComplex()
    for a, b in pairs:
        cc.add_cell([int(a), int(b)], rank=1)
    zone_sets = {z_id: frozenset(meta[meta.cell2_id == z_id].cell0_id.tolist()) for z_id in range(n2)}
    for s in zone_sets.values():
        cc.add_cell(sorted(s), rank=2)
    row, col, M = cc.incidence_matrix(1, 2, index=True)
    r_inv, c_inv = {v: frozenset(k) for k, v in row.items()}, {v: frozenset(k) for k, v in col.items()}
    M = sp.coo_matrix(M)
    theirs = {(r_inv[i], c_inv[j]) for i, j in zip(M.row, M.col)}
    b2 = sp.coo_matrix(B2)
    ours = {(frozenset(pairs[i].tolist()), zone_sets[j]) for i, j in zip(b2.row, b2.col)}
    checks["B2_matches_toponetx"] = theirs == ours
    assert checks["B2_matches_toponetx"], "B2 differs from toponetx"
    log(f"checks: {checks}")

    # ---- write
    samples = prs[["pr_id", "repo_id", "cutoff_ts", "split_time", "split_repo", "label"]].copy()
    samples.insert(0, "sample_id", np.arange(len(prs)))
    samples.to_parquet(out / "samples.parquet", index=False)
    meta[["cell0_id", "name", "zone", "kind"]].to_parquet(out / "cells_0.parquet", index=False)
    cells1[["cell1_id", "src", "dst", "src_name", "dst_name", "zone", "similarity", "regime",
            "bidirectional"]] \
        .to_parquet(out / "cells_1.parquet", index=False)
    pd.DataFrame({"cell2_id": range(n2), "zone": zones, "n_0cells": zone_sizes.to_numpy()}) \
        .to_parquet(out / "cells_2.parquet", index=False)
    frame(H0, names0, "sample_id", samples.sample_id).to_parquet(out / f"{VALUE_FILES[0]}.parquet", index=False)
    names1 = [f"{e}:{end}" for e in cells1.cell1_id for end in ("src", "dst")]
    frame(H1.reshape(len(prs), -1), names1, "sample_id", samples.sample_id) \
        .to_parquet(out / f"{VALUE_FILES[1]}.parquet", index=False)
    names2 = [f"{z}:{s}" for z in zones for s in stats2]
    frame(H2.reshape(len(prs), -1), names2, "sample_id", samples.sample_id) \
        .to_parquet(out / f"{VALUE_FILES[2]}.parquet", index=False)
    for k, v in mats.items():
        save_matrix(out, k, v)

    manifest = {
        "args": vars(args), "counts": {"n0": n0, "n1": n1, "n2": n2, "samples": len(prs)},
        "split_counts": prs.split_time.value_counts().to_dict(), "merge_rate": float(prs.label.mean()),
        "dropped_constant_columns": const, "zones": zones, "checks": checks,
        "nnz": {k: int(v.nnz) for k, v in mats.items()},
        "cochain_shapes": {"X0": [len(prs), n0], "X1": [len(prs), n1, 2], "X2": [len(prs), n2, 4]},
        "H1_reshape": f"{VALUE_FILES[1]}.parquet columns are '<cell1_id>:src', '<cell1_id>:dst' "
                      "-> reshape (n, n1, 2)",
        "H2_reshape": f"{VALUE_FILES[2]}.parquet columns are '<zone>:<mean|std|median|range>' "
                      "-> reshape (n, n2, 4)",
        "scaler": {"cols": [names0[i] for i in cont], "mean": mu.tolist(), "std": sd.tolist()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
