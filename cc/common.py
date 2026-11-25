"""Helpers shared by build_cc_entity.py and build_cc_column.py.

Both builders sample the same PRs for the same --max-prs/--seed, so the two
complex designs can be compared on an identical cohort.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

T0 = time.time()

# Output file names: paper symbol (HAID / TDL notation) + plain-English meaning.
MATRIX_FILES = {
    "B1": "B1_incidence_0to1",
    "B1_signed": "B1_incidence_0to1_signed",
    "B2": "B2_incidence_1to2",
    "B02": "B02_membership_0to2",
    "P2": "P2_source_pr_of_1cells",
    "A0": "A0_adjacency_0cells",
    "A1": "A1_adjacency_1cells",
    "A2": "A2_adjacency_2cells",
    "A2_link": "A2_adjacency_2cells_via_links",
}
FEATURE_FILES = {0: "X0_features_0cells", 1: "X1_features_1cells", 2: "X2_features_2cells"}
VALUE_FILES = {0: "H0_values_per_pr", 1: "H1_values_per_pr", 2: "H2_values_per_pr"}


def save_matrix(out, key: str, m) -> None:
    sp.save_npz(out / f"{MATRIX_FILES[key]}.npz", m)


# Columns of pr_features.parquet that are never model inputs.
NON_FEATURES = ["pr_id", "repo_id", "cutoff_ts", "label", "split_time", "split_repo"]


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sample_prs(pf: pd.DataFrame, max_prs: str, seed: int) -> pd.DataFrame:
    """Sample whole repositories until the PR budget is reached ('all' = no sampling)."""
    if max_prs == "all":
        return pf
    budget = int(max_prs)
    sizes = pf.groupby("repo_id").size()
    order = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    chosen, total = [], 0
    for repo in order:
        n = int(sizes[repo])
        if total + n <= budget:
            chosen.append(repo)
            total += n
        if total >= budget:
            break
    return pf[pf.repo_id.isin(chosen)]


def fit_scaler(X: np.ndarray, rows: np.ndarray, cols: list[int], mask_rows=None):
    """z-score stats from `rows` only (the train split). With mask_rows, only rows
    where column k applies are used, so zero-padding does not skew the stats."""
    mu, sd = np.zeros(len(cols)), np.ones(len(cols))
    for k, j in enumerate(cols):
        v = X[rows, j]
        if mask_rows is not None:
            v = v[mask_rows[rows, k]]
        if len(v):
            mu[k], sd[k] = v.mean(), v.std() or 1.0
    return mu, sd


def apply_scaler(X, cols, mu, sd, mask_rows=None):
    X = X.copy()
    for k, j in enumerate(cols):
        z = (X[:, j] - mu[k]) / sd[k]
        X[:, j] = np.where(mask_rows[:, k], z, 0.0) if mask_rows is not None else z
    return X


def binary(m) -> sp.csr_matrix:
    m = sp.csr_matrix(m, dtype=np.float32)
    m.data[:] = 1.0
    return m


def offdiag_binary(m) -> sp.csr_matrix:
    m = sp.coo_matrix(m)
    k = m.row != m.col
    out = sp.csr_matrix((np.ones(k.sum(), np.float32), (m.row[k], m.col[k])), shape=m.shape)
    out.sum_duplicates()
    out.data[:] = 1.0
    return out


def containment(B1, B02) -> sp.csr_matrix:
    """B2[x, y] = 1 iff 1-cell x is a subset of 2-cell y (HAID Sec. II-B; TopoX)."""
    m = (B1.T @ B02).tocsr()
    m.data = (m.data == 2).astype(np.float32)
    m.eliminate_zeros()
    return m


def frame(X: np.ndarray, names: list[str], index_name: str, index) -> pd.DataFrame:
    df = pd.DataFrame(X.astype(np.float32), columns=names)
    df.insert(0, index_name, np.asarray(index))
    return df
