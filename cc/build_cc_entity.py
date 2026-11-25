"""Build the combinatorial complex (CC) for the AIDev merge-outcome task.

Design (see the group's "2-Cell Design Decisions" doc; follows HAID, Avdalovic et al.):

  rank 0  commit, file, person (reviewer / non-bot commit author), review, description
  rank 1  directed links: commit->file, author->commit, reviewer->commit,
          reviewer->file, reviewer->review, description->review
  rank 2  one cell per PR = the set of its 0-cells and the 1-cells among them

  B1 (n0 x n1); B2 (n1 x n2) by containment, B2[x,y]=1 iff x is a subset of y
  (paper Sec. II-B); B02 = 0-cells of each PR. P2 records which PR produced
  each 1-cell and only decides which cells enter each split complex.
  A0: 0-cells joined by a 1-cell        (paper: devices joined by a link)
  A1: 1-cells inside the same PR         (paper: links under the same PLC)
  A2: PRs that share a 0-cell            (paper: zones that share a device)

  X0: type one-hot + type-specific features (zero-padded)
  X1: type multi-hot + X0[src] + X0[dst]  (paper: concat of endpoint values)
  X2: per-type pooled stats of member 0-cells (mean/std continuous, median/range
      discrete) + 1-cell counts per type + pr_features

Leakage: complexes are built per time split. The train complex holds only train
PRs; val holds train+val; test holds all. All scalers are fit on the train
complex. Every input table already contains only pre-cutoff information.

Usage:
  python cc/build_cc_entity.py                       # ~12k PRs sampled as whole repos
  python cc/build_cc_entity.py --max-prs all         # every PR (large)
  python cc/build_cc_entity.py --check               # + toponetx cross-check on a small sample
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (FEATURE_FILES, apply_scaler, binary, containment, fit_scaler, frame, log,
                    offdiag_binary, sample_prs, save_matrix)

TYPES0 = ["commit", "file", "person", "review", "description"]
TYPES1 = ["commit_file", "author_commit", "reviewer_commit",
          "reviewer_file", "reviewer_review", "description_review"]
SPLIT_SCOPE = {"train": ["train"], "val": ["train", "val"], "test": ["train", "val", "test"]}

EXT_GROUPS = {
    "code": {"ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "cs", "go", "java", "rs", "cpp", "cc",
             "c", "h", "hpp", "kt", "php", "rb", "swift", "sh", "ps1", "sql", "vue", "svelte",
             "dart", "scala", "m", "mm", "lua", "r", "pl", "ex", "exs", "clj", "fs", "zig"},
    "doc": {"md", "mdx", "rst", "txt", "adoc"},
    "config": {"json", "yml", "yaml", "toml", "xml", "lock", "csproj", "ini", "cfg", "gradle",
               "properties", "gitignore", "env", "sln", "editorconfig", "dockerignore"},
}




# ----------------------------------------------------------------------------- load

def load(data: Path) -> dict[str, pd.DataFrame]:
    g = data / "graph"
    t = {name: pd.read_parquet(g / f"{name}.parquet") for name in [
        "nodes_file", "nodes_person", "nodes_commit", "nodes_review", "nodes_pr",
        "rel_pr_repo", "rel_pr_review", "rel_review_reviewer", "rel_pr_commit",
        "rel_commit_author", "rel_pr_commit_file", "rel_pr_review_reviewer_file"]}
    t["pr_features"] = pd.read_parquet(data / "pr_features.parquet")
    t["commits"] = pd.read_parquet(data / "commits_at_cutoff.parquet",
                                   columns=["sha", "commit_stats_total",
                                            "commit_stats_additions", "commit_stats_deletions"])
    return t



# ----------------------------------------------------------------------------- cells

def build_cells(t: dict, pf: pd.DataFrame):
    pr_map = t["rel_pr_repo"][["pr_id", "pr_idx"]]
    prs = pf.merge(pr_map, on="pr_id").sort_values(["cutoff_ts", "pr_id"]).reset_index(drop=True)
    prs["cell2_id"] = np.arange(len(prs))
    keep = set(prs.pr_idx)
    bots = set(t["nodes_person"].loc[t["nodes_person"].is_bot, "login_idx"])

    rev = t["rel_pr_review"][["pr_idx", "review_idx", "state"]]
    rev = rev[rev.pr_idx.isin(keep)].merge(
        t["rel_review_reviewer"][["review_idx", "person_idx"]], on="review_idx")
    pc = t["rel_pr_commit"][["pr_idx", "commit_idx"]]
    pc = pc[pc.pr_idx.isin(keep)].drop_duplicates()

    def rows(df, t1, st, sc, dt, dc):
        return pd.DataFrame({"pr_idx": df.pr_idx.to_numpy(), "t1": t1,
                             "st": st, "sn": df[sc].to_numpy(), "dt": dt, "dn": df[dc].to_numpy()})

    cf = t["rel_pr_commit_file"][["pr_idx", "commit_idx", "file_idx"]]
    cf = cf[cf.pr_idx.isin(keep)].drop_duplicates()
    ca = t["rel_commit_author"][["pr_id", "commit_idx", "person_idx"]].merge(pr_map, on="pr_id")
    ca = ca[ca.pr_idx.isin(keep) & ~ca.person_idx.isin(bots)].drop_duplicates(
        ["pr_idx", "commit_idx", "person_idx"])
    rc = rev[["pr_idx", "person_idx"]].merge(pc, on="pr_idx")
    rf = t["rel_pr_review_reviewer_file"][["pr_idx", "person_idx", "file_idx"]]
    rf = rf[rf.pr_idx.isin(keep)].drop_duplicates()
    rev["desc"] = rev.pr_idx

    ev = pd.concat([
        rows(cf, "commit_file", "commit", "commit_idx", "file", "file_idx"),
        rows(ca, "author_commit", "person", "person_idx", "commit", "commit_idx"),
        rows(rc, "reviewer_commit", "person", "person_idx", "commit", "commit_idx"),
        rows(rf, "reviewer_file", "person", "person_idx", "file", "file_idx"),
        rows(rev, "reviewer_review", "person", "person_idx", "review", "review_idx"),
        rows(rev, "description_review", "description", "desc", "review", "review_idx"),
    ], ignore_index=True)
    log(f"1-cell events: {len(ev):,}")

    # ---- 0-cells: one global id per (type, native id)
    ends = pd.concat([ev[["st", "sn"]].set_axis(["type", "native"], axis=1),
                      ev[["dt", "dn"]].set_axis(["type", "native"], axis=1)])
    cells0 = ends.drop_duplicates()
    cells0["type"] = pd.Categorical(cells0["type"], TYPES0)
    cells0 = cells0.sort_values(["type", "native"]).reset_index(drop=True)
    cells0["cell0_id"] = np.arange(len(cells0))
    cells0["type"] = cells0["type"].astype(str)
    key = cells0.set_index(["type", "native"]).cell0_id
    ev["u"] = key.reindex(pd.MultiIndex.from_arrays([ev.st, ev.sn])).to_numpy()
    ev["v"] = key.reindex(pd.MultiIndex.from_arrays([ev.dt, ev.dn])).to_numpy()

    # ---- 1-cells: one cell per SET {u, v}. reviewer->commit and author->commit can
    # coincide (a reviewer who also authored a commit): merged, both type flags kept.
    ev["a"], ev["b"] = np.minimum(ev.u, ev.v), np.maximum(ev.u, ev.v)
    flags = pd.crosstab([ev.a, ev.b], ev.t1).reindex(columns=TYPES1, fill_value=0).clip(upper=1)
    first = ev.drop_duplicates(["a", "b"]).set_index(["a", "b"])[["u", "v"]]
    cells1 = first.join(flags).reset_index().rename(columns={"u": "src", "v": "dst"})
    reversed_ = ev.merge(cells1[["a", "b", "src"]], on=["a", "b"])
    n_dir_conflict = int((reversed_.u != reversed_.src).sum())
    cells1["cell1_id"] = np.arange(len(cells1))
    ev = ev.merge(cells1[["a", "b", "cell1_id"]], on=["a", "b"])
    merged_types = int((cells1[TYPES1].sum(axis=1) > 1).sum())
    log(f"cells: n0={len(cells0):,} n1={len(cells1):,} n2={len(prs):,} "
        f"(merged multi-type 1-cells: {merged_types:,}, direction conflicts: {n_dir_conflict})")

    ev = ev.merge(prs[["pr_idx", "cell2_id"]], on="pr_idx")
    m12 = ev[["cell1_id", "cell2_id"]].drop_duplicates()
    cells1 = cells1.drop(columns=["a", "b"])
    return cells0, cells1, prs, m12, rev, {"merged_multitype_1cells": merged_types,
                                           "direction_conflicts": n_dir_conflict}


# ----------------------------------------------------------------------------- matrices



def incidence(cells1, m12, n0, n1, n2):
    r = np.concatenate([cells1.src.to_numpy(), cells1.dst.to_numpy()])
    c = np.concatenate([cells1.cell1_id.to_numpy()] * 2)
    s = np.concatenate([-np.ones(n1), np.ones(n1)]).astype(np.float32)
    B1s = sp.csr_matrix((s, (r, c)), shape=(n0, n1))
    B1 = binary(B1s)
    # P2 = provenance: which PR produced each 1-cell. It decides which cells exist in
    # each split complex; the incidence B2 itself is containment (below).
    P2 = sp.csr_matrix((np.ones(len(m12), np.float32),
                        (m12.cell1_id.to_numpy(), m12.cell2_id.to_numpy())), shape=(n1, n2))
    return B1, B1s, P2



def neighborhoods(B1, P2, a1_mode: str, max_a1_nnz: float):
    B02 = binary(B1 @ P2)          # 0-cells of each PR
    B2 = containment(B1, B02)
    A0 = offdiag_binary(B1 @ B1.T)
    if a1_mode == "same2cell":
        sizes = np.asarray(B2.sum(axis=0)).ravel()
        est = float((sizes ** 2).sum())
        if est > max_a1_nnz:
            raise SystemExit(
                f"A1 (same 2-cell) would hold ~{est:,.0f} entries (> --max-a1-nnz {max_a1_nnz:,.0f}). "
                "Use a smaller --max-prs, raise --max-a1-nnz, or pass --a1 shared0cell.")
        A1 = offdiag_binary(B2 @ B2.T)
    elif a1_mode == "shared0cell":
        A1 = offdiag_binary(B1.T @ B1)
    else:
        A1 = sp.csr_matrix((B2.shape[0], B2.shape[0]), dtype=np.float32)
    A2 = offdiag_binary(B02.T @ B02)
    return B2, B02, A0, A1, A2


# ----------------------------------------------------------------------------- features

def ext_group(ext: pd.Series) -> pd.Series:
    e = ext.fillna("").str.lower()
    out = pd.Series("other", index=e.index)
    for name, exts in EXT_GROUPS.items():
        out[e.isin(exts)] = name
    return out


def features0(t, cells0, prs, rev):
    """Raw (unscaled) rank-0 features. Returns frame + names of continuous cols."""
    n0 = len(cells0)
    X = pd.DataFrame(index=range(n0))
    for ty in TYPES0:
        X[f"is_{ty}"] = (cells0.type == ty).astype(np.float32).to_numpy()

    # commit
    cm = t["commits"].drop_duplicates("sha").merge(t["nodes_commit"], on="sha")
    c = cells0[cells0.type == "commit"].merge(cm, left_on="native", right_on="sha_idx", how="left")
    for col in ["commit_stats_total", "commit_stats_additions", "commit_stats_deletions"]:
        X[f"commit_{col.split('_')[-1]}_log"] = 0.0
        X.loc[c.cell0_id.to_numpy(), f"commit_{col.split('_')[-1]}_log"] = \
            np.log1p(c[col].fillna(0).clip(lower=0)).to_numpy()

    # file
    f = cells0[cells0.type == "file"].merge(t["nodes_file"], left_on="native", right_on="file_key_idx")
    X["file_is_test"] = 0.0
    X.loc[f.cell0_id.to_numpy(), "file_is_test"] = f.is_test.astype(float).to_numpy()
    grp = ext_group(f.ext)
    for name in ["code", "doc", "config", "other"]:
        X[f"file_ext_{name}"] = 0.0
        X.loc[f.cell0_id.to_numpy(), f"file_ext_{name}"] = (grp == name).astype(float).to_numpy()

    # review + description (one per PR), values from pr_features (all pre-cutoff)
    pf = prs.set_index("pr_idx")
    r = cells0[cells0.type == "review"].merge(rev[["review_idx", "pr_idx"]],
                                              left_on="native", right_on="review_idx")
    rp = pf.loc[r.pr_idx]
    for s in ["APPROVED", "CHANGES_REQUESTED", "COMMENTED"]:
        X[f"review_state_{s.lower()}"] = 0.0
        X.loc[r.cell0_id.to_numpy(), f"review_state_{s.lower()}"] = \
            (rp.first_review_state == s).astype(float).to_numpy()
    rev_cont = ["first_review_body_len_chars", "first_review_body_words", "n_first_review_comments",
                "n_first_review_commented_files", "first_review_comments_total_chars"]
    for col in rev_cont:
        X[f"review_{col}_log"] = 0.0
        X.loc[r.cell0_id.to_numpy(), f"review_{col}_log"] = np.log1p(rp[col].fillna(0)).to_numpy()

    d = cells0[cells0.type == "description"]
    dp = pf.loc[d.native]
    desc_cont = ["title_len_chars", "title_words", "body_len_chars", "body_words", "body_n_test_mentions"]
    for col in desc_cont:
        X[f"desc_{col}_log"] = 0.0
        X.loc[d.cell0_id.to_numpy(), f"desc_{col}_log"] = np.log1p(dp[col].fillna(0)).to_numpy()
    for col in ["body_has_testing_section", "body_has_checklist"]:
        X[f"desc_{col}"] = 0.0
        X.loc[d.cell0_id.to_numpy(), f"desc_{col}"] = dp[col].astype(float).to_numpy()

    cont = [c for c in X.columns if c.endswith("_log")]
    return X.astype(np.float32), cont




def features2(prs, cells0, cells1, X0: np.ndarray, names0, B02, B2):
    """Rank-2: HAID-style pooled stats of member 0-cells per type + 1-cell counts + pr_features."""
    mem = sp.coo_matrix(B02)
    m = pd.DataFrame({"c0": mem.row, "c2": mem.col})
    m["type"] = cells0.type.to_numpy()[m.c0]
    n2 = len(prs)
    parts = {}
    pool_spec = {"commit": [n for n in names0 if n.startswith("commit_")],
                 "file": [n for n in names0 if n.startswith("file_")],
                 "person": []}
    for ty, cols in pool_spec.items():
        sub = m[m.type == ty]
        parts[f"pool_{ty}_count_log"] = np.log1p(np.bincount(sub.c2, minlength=n2))
        if not cols:
            continue
        idx = [names0.index(c) for c in cols]
        vals = pd.DataFrame(X0[sub.c0.to_numpy()][:, idx], columns=cols)
        vals["c2"] = sub.c2.to_numpy()
        g = vals.groupby("c2")
        for c in cols:
            if c.endswith("_log"):      # continuous -> mean, std
                stats = {"mean": g[c].mean(), "std": g[c].std(ddof=0)}
            else:                        # discrete -> median, range
                stats = {"median": g[c].median(), "range": g[c].max() - g[c].min()}
            for s, ser in stats.items():
                parts[f"pool_{c}_{s}"] = ser.reindex(range(n2), fill_value=0).to_numpy()

    b2 = sp.coo_matrix(B2)
    tf = cells1[TYPES1].to_numpy()[b2.row]
    for k, ty in enumerate(TYPES1):
        parts[f"n1_{ty}_log"] = np.log1p(np.bincount(b2.col, weights=tf[:, k], minlength=n2))

    drop = {"pr_id", "repo_id", "cutoff_ts", "label", "split_time", "split_repo", "pr_idx",
            "cell2_id", "agent", "first_review_state"}
    num = [c for c in prs.columns if c not in drop]
    no_log = {"cutoff_hour_utc", "cutoff_dayofweek", "frac_test_file_rows",
              "body_has_testing_section", "body_has_checklist"}
    for c in num:
        v = prs[c].astype(float).fillna(0).to_numpy()
        parts[c if c in no_log else f"{c}_log"] = v if c in no_log else np.log1p(np.clip(v, 0, None))
    onehot = []
    for col, levels in [("agent", sorted(prs.agent.dropna().unique())),
                        ("first_review_state", ["APPROVED", "CHANGES_REQUESTED", "COMMENTED"])]:
        for lv in levels:
            parts[f"{col}_{lv}"] = (prs[col] == lv).astype(float).to_numpy()
            onehot.append(f"{col}_{lv}")
    X2 = pd.DataFrame(parts).astype(np.float32)
    return X2, [c for c in X2.columns if c not in onehot]


# ----------------------------------------------------------------------------- split complexes

def subcomplex(B1, P2, scope_cols, a1_mode, max_a1_nnz):
    """Cells produced by in-scope PRs only; incidence by containment within them."""
    c2 = np.asarray(scope_cols)
    c1 = np.flatnonzero(np.asarray(P2[:, c2].sum(axis=1)).ravel())
    c0 = np.flatnonzero(np.asarray(B1[:, c1].sum(axis=1)).ravel())
    b1, p2 = B1[c0][:, c1].tocsr(), P2[c1][:, c2].tocsr()
    b2, B02, A0, A1, A2 = neighborhoods(b1, p2, a1_mode, max_a1_nnz)
    return c0, c1, c2, {"B1": b1, "B2": b2, "B02": B02, "A0": A0, "A1": A1, "A2": A2}


# ----------------------------------------------------------------------------- checks

def validate(cells0, cells1, prs, B1, B2, P2, B02, splits) -> dict:
    out = {}
    assert (P2 - P2.multiply(B2)).nnz == 0, "a 1-cell is not contained in the PR that produced it"
    sizes2 = np.asarray(B02.sum(axis=0)).ravel()
    out["min_0cells_per_2cell"] = int(sizes2.min())
    assert sizes2.min() >= 3, "a 2-cell has < 3 0-cells and may coincide with a 1-cell"
    desc = sp.coo_matrix(B02[(cells0.type == "description").to_numpy()])
    assert np.bincount(desc.col, minlength=len(prs)).max() == 1, "2-cells must each own one description"
    pairs = np.sort(cells1[["src", "dst"]].to_numpy(), axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs), "duplicate 1-cell sets"
    assert (np.asarray(B1.sum(axis=0)).ravel() == 2).all(), "every 1-cell has exactly 2 endpoints"
    assert (np.asarray(B1.sum(axis=1)).ravel() >= 1).all(), "isolated 0-cell"
    assert (np.asarray(B2.sum(axis=0)).ravel() >= 1).all(), "2-cell with no 1-cells"
    # time leakage: train complex holds only train PRs, and all of them precede val/test
    tr = prs.loc[splits["train"][2]]
    assert set(tr.split_time) == {"train"}
    later = prs[prs.split_time != "train"]
    if len(later):
        out["train_max_cutoff_before_later_min"] = bool(tr.cutoff_ts.max() <= later.cutoff_ts.min())
    out["passed"] = True
    return out


def toponetx_check(cells1, P2, B02, B2, n_prs: int = 30) -> dict:
    """Build a toponetx CC from a few PRs and compare its 1->2 incidence with our B2."""
    from toponetx.classes import CombinatorialComplex
    cols = np.arange(min(n_prs, P2.shape[1]))
    c1 = np.flatnonzero(np.asarray(P2[:, cols].sum(axis=1)).ravel())
    sub1 = cells1.set_index("cell1_id").loc[c1]
    edge = {i: frozenset({int(sub1.loc[i, "src"]), int(sub1.loc[i, "dst"])}) for i in c1}
    zone = {j: frozenset(np.flatnonzero(B02[:, j].toarray().ravel()).tolist()) for j in cols}
    cc = CombinatorialComplex()
    for e in edge.values():
        cc.add_cell(sorted(e), rank=1)
    for z in zone.values():
        cc.add_cell(sorted(z), rank=2)
    row, col, M = cc.incidence_matrix(1, 2, index=True)
    r_inv = {v: frozenset(k) for k, v in row.items()}
    c_inv = {v: frozenset(k) for k, v in col.items()}
    M = sp.coo_matrix(M)
    theirs = {(r_inv[i], c_inv[j]) for i, j in zip(M.row, M.col)}
    sub = sp.coo_matrix(B2[c1][:, cols])
    ours = {(edge[c1[i]], zone[cols[j]]) for i, j in zip(sub.row, sub.col)}
    return {"prs": int(len(cols)), "pairs_toponetx": len(theirs), "pairs_ours": len(ours),
            "B2_matches_toponetx": theirs == ours}


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None, help="default: data/cc/<run-name>")
    ap.add_argument("--max-prs", default="12000", help="integer budget, or 'all'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--a1", choices=["same2cell", "shared0cell", "none"], default="same2cell",
                    help="same2cell = paper's definition (links under the same zone)")
    ap.add_argument("--max-a1-nnz", type=float, default=3e8)
    ap.add_argument("--check", action="store_true", help="cross-check B2 against toponetx")
    args = ap.parse_args()

    data = Path(args.data_dir)
    run = f"entity_prs-{args.max_prs}_seed-{args.seed}"
    out = Path(args.out_dir) if args.out_dir else data / "cc" / run
    out.mkdir(parents=True, exist_ok=True)

    t = load(data)
    pf = sample_prs(t["pr_features"], args.max_prs, args.seed)
    log(f"sampled {len(pf):,} PRs from {pf.repo_id.nunique():,} repos "
        f"(merge rate {pf.label.mean():.3f}; split {pf.split_time.value_counts().to_dict()})")

    cells0, cells1, prs, m12, rev, stats = build_cells(t, pf)
    n0, n1, n2 = len(cells0), len(cells1), len(prs)
    B1, B1s, P2 = incidence(cells1, m12, n0, n1, n2)
    B02 = binary(B1 @ P2)
    B2 = containment(B1, B02)
    log(f"B2 by containment: {B2.nnz:,} entries ({B2.nnz - P2.nnz:,} beyond provenance)")

    splits = {}
    for s, scope in SPLIT_SCOPE.items():
        cols = np.flatnonzero(prs.split_time.isin(scope).to_numpy())
        if len(cols) == 0:
            continue
        splits[s] = subcomplex(B1, P2, cols, args.a1, args.max_a1_nnz)
        c0, c1, c2, m = splits[s]
        log(f"{s:5s} complex: n0={len(c0):,} n1={len(c1):,} n2={len(c2):,} | nnz "
            + " ".join(f"{k}={v.nnz:,}" for k, v in m.items()))

    # features: raw -> scaled with stats from the train complex only
    X0df, cont0 = features0(t, cells0, prs, rev)
    names0 = list(X0df.columns)
    X0 = X0df.to_numpy()
    tr0, tr2 = splits["train"][0], splits["train"][2]
    cidx0 = [names0.index(c) for c in cont0]
    owner = {c: f"is_{'description' if c.startswith('desc_') else c.split('_')[0]}" for c in cont0}
    applies0 = np.stack([X0[:, names0.index(owner[c])] > 0 for c in cont0], axis=1)
    mu0, sd0 = fit_scaler(X0, tr0, cidx0, applies0)
    X0 = apply_scaler(X0, cidx0, mu0, sd0, applies0)

    tf = cells1[TYPES1].to_numpy(np.float32)
    X1 = np.hstack([tf, X0[cells1.src.to_numpy()], X0[cells1.dst.to_numpy()]])
    names1 = [f"is_{x}" for x in TYPES1] + [f"src_{n}" for n in names0] + [f"dst_{n}" for n in names0]

    X2df, cont2 = features2(prs, cells0, cells1, X0, names0, B02, B2)
    # drop columns that carry no information on train (e.g. one reviewer->review per PR)
    const2 = [c for c in X2df.columns if np.ptp(X2df[c].to_numpy()[tr2]) == 0]
    X2df = X2df.drop(columns=const2)
    cont2 = [c for c in cont2 if c not in const2]
    if const2:
        log(f"X2: dropped constant columns {const2}")
    names2 = list(X2df.columns)
    X2 = X2df.to_numpy()
    cidx2 = [names2.index(c) for c in cont2]
    mu2, sd2 = fit_scaler(X2, tr2, cidx2)
    X2 = apply_scaler(X2, cidx2, mu2, sd2)
    y = prs.label.to_numpy(np.int64)

    checks = validate(cells0, cells1, prs, B1, B2, P2, B02, splits)
    if args.check:
        checks["toponetx"] = toponetx_check(cells1, P2, B02, B2)
        log(f"toponetx check: {checks['toponetx']}")
        assert checks["toponetx"]["B2_matches_toponetx"], "B2 differs from toponetx"
    log(f"checks: {checks}")

    # ---- write
    cells0.to_parquet(out / "cells_0.parquet", index=False)
    cells1.to_parquet(out / "cells_1.parquet", index=False)
    prs[["cell2_id", "pr_idx", "pr_id", "repo_id", "cutoff_ts", "split_time", "split_repo", "label"]] \
        .to_parquet(out / "cells_2.parquet", index=False)
    frame(X0, names0, "cell0_id", cells0.cell0_id).to_parquet(out / f"{FEATURE_FILES[0]}.parquet", index=False)
    frame(X1, names1, "cell1_id", cells1.cell1_id).to_parquet(out / f"{FEATURE_FILES[1]}.parquet", index=False)
    frame(X2, names2, "cell2_id", prs.cell2_id).to_parquet(out / f"{FEATURE_FILES[2]}.parquet", index=False)
    for key, m in {"B1": B1, "B1_signed": B1s, "B2": B2, "B02": B02, "P2": P2}.items():
        save_matrix(out, key, m)
    for s, (c0, c1, c2, m) in splits.items():
        d = out / "splits" / s
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "cell0_ids.npy", c0)
        np.save(d / "cell1_ids.npy", c1)
        np.save(d / "cell2_ids.npy", c2)
        np.save(d / "loss_mask.npy", (prs.split_time.to_numpy()[c2] == s))
        for k, v in m.items():
            save_matrix(d, k, v)

    manifest = {
        "args": vars(args), "counts": {"n0": n0, "n1": n1, "n2": n2},
        "counts_by_type0": cells0.type.value_counts().to_dict(),
        "counts_by_type1": {k: int(cells1[k].sum()) for k in TYPES1},
        "split_counts": {s: {"n0": len(v[0]), "n1": len(v[1]), "n2": len(v[2]),
                             "loss_prs": int((prs.split_time.to_numpy()[v[2]] == s).sum())}
                         for s, v in splits.items()},
        "merge_rate": float(y.mean()), "stats": stats, "checks": checks,
        "dropped_constant_X2_columns": const2,
        "features": {"X0": names0, "X1": names1, "X2": names2},
        "scaler": {"X0": {"cols": cont0, "mean": mu0.tolist(), "std": sd0.tolist()},
                   "X2": {"cols": cont2, "mean": mu2.tolist(), "std": sd2.tolist()}},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
