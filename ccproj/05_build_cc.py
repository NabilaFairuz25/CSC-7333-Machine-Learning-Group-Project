"""Step 5: build the rank-2 combinatorial complex (CC), one per time split.

Design (proposed by the group):

  0-cells (7 types): PR, commit, file, review, person, comment, repository
  1-cells (11 types): PR-Commit, Commit-File, PR-Review, Review-Person, Review-Comment,
            Comment-Person, Comment-Commit, Comment-File, Commit-Person, PR-Person (author),
            PR-Repository
  2-cells (6 types, 3 entities each):
      C1 PR-Commit-File          C2 PR-Review-Person        C3 Review-Comment-Person
      C4 Comment-Commit-File     C5 PR-Commit-Person        C6 PR-Repository-Person

  "Person" is the reviewer (C2), the comment author (C3), the commit author (C5) or the PR
  author (C6). Comment-Commit uses the commit the inline comment was originally posted on.

Matrices (definitions from "Beyond Flat Models", B_k[y, x] = 1 iff y is a subset of x):
  B1 (n0 x n1), B2 (n1 x n2): a 1-cell is in a 2-cell when both of its 0-cells are in it
  A0: 0-cells joined by a 1-cell
  A1: 1-cells in a common 2-cell ("upper", default) or sharing a 0-cell ("lower")
  A2: 2-cells sharing a 0-cell
  M : 0-cell membership in 2-cells (n0 x n2)
The merge prediction is made for each PR 0-cell (pr_node.npy gives their row in X0).

Leakage: every input is from at/before the first human review (data/ tables). A separate
complex is built for train / val / test (split_time), so a PR only exchanges messages with
PRs of its own split. All scalers are fit on the training complex only. Each 0-cell feature
block is scaled using only the cells of its own type, so other types stay at 0 in it.

Usage:
    python 05_build_cc.py                        # default: all PRs
    python 05_build_cc.py --max-prs 12000        # sample whole repos up to 12,000 PRs (less memory)
    python 05_build_cc.py --drop-bot-persons     # leave bot accounts out of the person 0-cells
    python 05_build_cc.py --cap 20 --cap-a2 3    # neighbor caps for A1 and A2 (memory)
    python 05_build_cc.py --verify               # check B1/B2 against TopoNetX
"""
import argparse
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import CC_DIR, SPLITS, find_data_dir, is_bot, save_sparse

CELL0_TYPES = ["pr", "commit", "file", "review", "person", "comment", "repository"]
CELL1_TYPES = ["PR-Commit", "Commit-File", "PR-Review", "Review-Person", "Review-Comment",
               "Comment-Person", "Comment-Commit", "Comment-File", "Commit-Person",
               "PR-Person(author)", "PR-Repository"]
CELL2_TYPES = ["C1 PR-Commit-File", "C2 PR-Review-Person", "C3 Review-Comment-Person",
               "C4 Comment-Commit-File", "C5 PR-Commit-Person", "C6 PR-Repository-Person"]
PREFIX = {"pr": "pr:", "commit": "c:", "file": "f:", "review": "r:", "person": "p:",
          "comment": "cm:", "repository": "repo:"}
EXTS = ["py", "js", "ts", "tsx", "jsx", "java", "go", "rs", "rb", "php", "cs", "cpp", "c", "h",
        "md", "json", "yml", "yaml", "toml", "html", "css", "txt", "sh", "lock", "sql", "ipynb"]
STATUSES = ["added", "modified", "removed", "renamed"]
REVIEW_STATES = ["APPROVED", "CHANGES_REQUESTED", "COMMENTED"]
NOT_FEATURES = {"pr_id", "repo_id", "cutoff_ts", "label", "split_time", "split_repo"}


# --------------------------------------------------------------------------- load
def load(data_dir):
    t = {
        "pf": pd.read_parquet(data_dir / "pr_features.parquet"),
        "fr": pd.read_parquet(data_dir / "first_review.parquet"),
        "frc": pd.read_parquet(data_dir / "first_review_comments.parquet",
                               columns=["id", "pull_request_review_id", "user", "path",
                                        "original_commit_id", "body", "in_reply_to_id", "pr_id"]),
        "cm": pd.read_parquet(data_dir / "commits_at_cutoff.parquet"),
        "fc": pd.read_parquet(data_dir / "file_changes_at_cutoff.parquet",
                              columns=["pr_id", "sha", "filename", "file_key", "status",
                                       "additions", "deletions"]),
        "author": pd.read_parquet(data_dir / "graph" / "rel_pr_author.parquet", columns=["pr_id", "login"]),
    }
    print({k: len(v) for k, v in t.items()})
    return t


def sample_repos(pf, max_prs, seed):
    """Keep whole repositories (random order) until max_prs PRs are reached."""
    if not max_prs or max_prs >= len(pf):
        return pf
    rng = np.random.default_rng(seed)
    sizes = pf.groupby("repo_id").size()
    order = rng.permutation(sizes.index.to_numpy())
    cum = sizes.loc[order].cumsum()
    keep = cum[cum <= max_prs].index
    out = pf[pf["repo_id"].isin(keep)]
    print(f"sampled {len(keep):,} repos -> {len(out):,} PRs (cap {max_prs:,})")
    return out


# --------------------------------------------------------------------------- helpers
def group_adjacency(G, cap: int, rng) -> sp.csr_matrix:
    """Members x members adjacency: members sharing a group (column of G) are neighbors.

    Groups with more than cap+1 members would create a dense block, so each member is
    linked to at most `cap` random co-members of that group (cap <= 0 means no cap).
    """
    G = G.tocsc()
    n = G.shape[0]
    rows, cols = [], []
    for j in range(G.shape[1]):
        m = G.indices[G.indptr[j]:G.indptr[j + 1]]
        k = len(m)
        if k < 2:
            continue
        if cap <= 0 or k <= cap + 1:
            r = np.repeat(m, k)
            c = np.tile(m, k)
            keep = r != c
            rows.append(r[keep]); cols.append(c[keep])
        else:
            pick = rng.integers(0, k - 1, size=(k, cap))
            pick += pick >= np.arange(k)[:, None]          # skip self
            rows.append(np.repeat(m, cap)); cols.append(m[pick].ravel())
    if not rows:
        return sp.csr_matrix((n, n), dtype=np.float32)
    r = np.concatenate(rows); c = np.concatenate(cols)
    A = sp.coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    A.setdiag(0); A.eliminate_zeros()
    return A


def onehot(values, vocab):
    v = pd.Series(values).astype("string").fillna("")
    return np.stack([(v == x).to_numpy() for x in vocab], axis=1).astype(np.float32)


def log1p(x):
    return np.log1p(np.clip(np.asarray(x, dtype=np.float64), 0, None)).astype(np.float32)


def key(kind, values):
    return PREFIX[kind] + pd.Series(values).astype(str).to_numpy().astype(object)


# --------------------------------------------------------------------------- one split
def build_split(t, prs: pd.DataFrame, a1_mode, cap, cap_a2, drop_bots, rng):
    P = prs["pr_id"].to_numpy()
    pset = set(P)
    fr = t["fr"][t["fr"]["pr_id"].isin(pset)].copy()
    cm = t["cm"][t["cm"]["pr_id"].isin(pset)].copy()
    fc = t["fc"][t["fc"]["pr_id"].isin(pset)].copy()
    frc = t["frc"][t["frc"]["pr_id"].isin(pset)].copy()
    au = t["author"][t["author"]["pr_id"].isin(pset)].drop_duplicates("pr_id").copy()

    fr["reviewer"] = fr["reviewer"].astype("string").str.lower()
    cm["author_l"] = cm["author"].astype("string").str.lower()
    frc["user_l"] = frc["user"].astype("string").str.lower()
    au["login_l"] = au["login"].astype("string").str.lower()
    # person usable: not missing, and not a bot if --drop-bot-persons
    ok_person = lambda s: s.notna() & (~s.map(is_bot) if drop_bots else True)  # noqa: E731
    cm["p_ok"] = ok_person(cm["author_l"])
    frc["p_ok"] = ok_person(frc["user_l"])
    fr["p_ok"] = ok_person(fr["reviewer"])
    au["p_ok"] = ok_person(au["login_l"])

    # comment -> commit (originally posted on a kept commit of the same PR) and -> file
    pr_commits = set(zip(cm["pr_id"], cm["sha"].astype(str)))
    frc["c_ok"] = [(p, str(s)) in pr_commits for p, s in zip(frc["pr_id"], frc["original_commit_id"])]
    path2key = fc.drop_duplicates(["pr_id", "filename"]).set_index(["pr_id", "filename"])["file_key"]
    frc["file_key"] = path2key.reindex(list(zip(frc["pr_id"], frc["path"]))).to_numpy()
    frc["f_ok"] = frc["file_key"].notna()
    repo_of = prs.set_index("pr_id")["repo_id"]

    # ---- 1-cells: (key_a, key_b, type, status, add, del)
    E = []

    def e(a, b, ty, **attrs):
        d = pd.DataFrame({"ka": a, "kb": b, "type": ty})
        for k, v in attrs.items():
            d[k] = np.asarray(v)
        E.append(d)

    e(key("pr", cm["pr_id"]), key("commit", cm["sha"]), "PR-Commit")
    e(key("commit", fc["sha"]), key("file", fc["file_key"]), "Commit-File",
      status=fc["status"].astype(str).str.lower(), add=fc["additions"], dele=fc["deletions"])
    e(key("pr", fr["pr_id"]), key("review", fr["review_id"]), "PR-Review")
    e(key("review", fr.loc[fr.p_ok, "review_id"]), key("person", fr.loc[fr.p_ok, "reviewer"]), "Review-Person")
    e(key("review", frc["pull_request_review_id"]), key("comment", frc["id"]), "Review-Comment")
    e(key("comment", frc.loc[frc.p_ok, "id"]), key("person", frc.loc[frc.p_ok, "user_l"]), "Comment-Person")
    e(key("comment", frc.loc[frc.c_ok, "id"]), key("commit", frc.loc[frc.c_ok, "original_commit_id"]), "Comment-Commit")
    e(key("comment", frc.loc[frc.f_ok, "id"]), key("file", frc.loc[frc.f_ok, "file_key"]), "Comment-File")
    e(key("commit", cm.loc[cm.p_ok, "sha"]), key("person", cm.loc[cm.p_ok, "author_l"]), "Commit-Person")
    e(key("pr", au.loc[au.p_ok, "pr_id"]), key("person", au.loc[au.p_ok, "login_l"]), "PR-Person(author)")
    e(key("pr", P), key("repository", repo_of.loc[P].to_numpy()), "PR-Repository")
    E = pd.concat(E, ignore_index=True)

    # ---- 2-cells: (k1, k2, k3, type, status, add, del)
    T = []

    def tri(a, b, c, ty, **attrs):
        d = pd.DataFrame({"k1": a, "k2": b, "k3": c, "type": ty})
        for k, v in attrs.items():
            d[k] = np.asarray(v)
        T.append(d)

    tri(key("pr", fc["pr_id"]), key("commit", fc["sha"]), key("file", fc["file_key"]), CELL2_TYPES[0],
        status=fc["status"].astype(str).str.lower(), add=fc["additions"], dele=fc["deletions"])
    tri(key("pr", fr.loc[fr.p_ok, "pr_id"]), key("review", fr.loc[fr.p_ok, "review_id"]),
        key("person", fr.loc[fr.p_ok, "reviewer"]), CELL2_TYPES[1])
    tri(key("review", frc.loc[frc.p_ok, "pull_request_review_id"]), key("comment", frc.loc[frc.p_ok, "id"]),
        key("person", frc.loc[frc.p_ok, "user_l"]), CELL2_TYPES[2])
    c4 = frc[frc.c_ok & frc.f_ok]
    tri(key("comment", c4["id"]), key("commit", c4["original_commit_id"]), key("file", c4["file_key"]),
        CELL2_TYPES[3])
    tri(key("pr", cm.loc[cm.p_ok, "pr_id"]), key("commit", cm.loc[cm.p_ok, "sha"]),
        key("person", cm.loc[cm.p_ok, "author_l"]), CELL2_TYPES[4])
    tri(key("pr", au.loc[au.p_ok, "pr_id"]), key("repository", repo_of.loc[au.loc[au.p_ok, "pr_id"]].to_numpy()),
        key("person", au.loc[au.p_ok, "login_l"]), CELL2_TYPES[5])
    T = pd.concat(T, ignore_index=True)

    # ---- 0-cells: every key used by a 1-cell or 2-cell, plus every PR
    keys = pd.unique(np.concatenate([key("pr", P), E["ka"], E["kb"], T["k1"], T["k2"], T["k3"]]))
    cells0 = pd.DataFrame({"key": keys})
    cells0["type"] = cells0["key"].str.split(":", n=1).str[0].map({v[:-1]: k for k, v in PREFIX.items()})
    k2i = pd.Series(np.arange(len(cells0)), index=cells0["key"])
    n0 = len(cells0)

    # 1-cells are unordered pairs; one row per pair
    E["u"] = k2i.loc[E["ka"]].to_numpy(); E["v"] = k2i.loc[E["kb"]].to_numpy()
    E["a"] = np.minimum(E["u"], E["v"]); E["b"] = np.maximum(E["u"], E["v"])
    cells1 = E.drop_duplicates(["a", "b"]).reset_index(drop=True)
    n1 = len(cells1)
    cols = np.arange(n1)
    B1 = sp.csr_matrix((np.ones(2 * n1, np.float32),
                        (np.concatenate([cells1["a"], cells1["b"]]), np.concatenate([cols, cols]))),
                       shape=(n0, n1))

    # 2-cells are sets of three 0-cells; one row per set
    idx3 = np.sort(np.stack([k2i.loc[T[c]].to_numpy() for c in ["k1", "k2", "k3"]], axis=1), axis=1)
    T[["i1", "i2", "i3"]] = idx3
    cells2 = T.drop_duplicates(["i1", "i2", "i3"]).reset_index(drop=True)
    n2 = len(cells2)
    M = sp.csr_matrix((np.ones(3 * n2, np.float32),
                       (cells2[["i1", "i2", "i3"]].to_numpy().ravel(), np.repeat(np.arange(n2), 3))),
                      shape=(n0, n2))

    # B2: 1-cell y is in 2-cell x iff both endpoints of y are in x
    B2 = (B1.T @ M).tocsr()
    B2.data = (B2.data >= 2).astype(np.float32)
    B2.eliminate_zeros()

    # ---- validity checks
    assert np.asarray(B1.sum(axis=0)).ravel().min() == 2, "every 1-cell has exactly two 0-cells"
    assert (np.asarray(M.sum(axis=0)).ravel() == 3).all(), "every 2-cell has exactly three 0-cells"
    assert (cells2[["i1", "i2"]].to_numpy()[:, 0] != cells2["i2"].to_numpy()).all() and \
           (cells2["i2"].to_numpy() != cells2["i3"].to_numpy()).all(), "2-cell members must be distinct"

    # ---- neighborhoods
    A0 = ((B1 @ B1.T) > 0).astype(np.float32).tocsr(); A0.setdiag(0); A0.eliminate_zeros()
    A1 = group_adjacency(B2.tocsc() if a1_mode == "upper" else B1.T.tocsc(), cap, rng)
    A2 = group_adjacency(M.T.tocsc(), cap_a2, rng)         # 2-cells sharing a 0-cell (own cap: dense otherwise)

    pr_node = k2i.loc[key("pr", P)].to_numpy()
    return dict(prs=prs, P=P, cells0=cells0, cells1=cells1, cells2=cells2, B1=B1, B2=B2, M=M,
                A0=A0, A1=A1, A2=A2, pr_node=pr_node, cm=cm, fc=fc, fr=fr, frc=frc, au=au)


# --------------------------------------------------------------------------- features
def pr_table(prs, fit=None):
    """Numeric PR features (log1p for non-negative counts, median-imputed, standardized) + one-hots."""
    num = [c for c in prs.columns if c not in NOT_FEATURES and c not in ("agent", "first_review_state")
           and pd.api.types.is_numeric_dtype(prs[c])]
    X = prs[num].astype(float)
    if fit is None:
        nonneg = [c for c in X.columns if (X[c].dropna() >= 0).all()]
        fit = {"nonneg": nonneg, "med": X.median(), "cols": list(X.columns),
               "agents": sorted(prs["agent"].dropna().unique().tolist())}
    X = X.reindex(columns=fit["cols"])
    X[fit["nonneg"]] = np.log1p(X[fit["nonneg"]].clip(lower=0))
    X = X.fillna(fit["med"]).fillna(0).to_numpy(np.float32)
    if "mu" not in fit:
        fit["mu"], fit["sd"] = X.mean(axis=0), X.std(axis=0) + 1e-6
    X = (X - fit["mu"]) / fit["sd"]
    cat = np.concatenate([onehot(prs["agent"].to_numpy(), fit["agents"]),
                          onehot(prs["first_review_state"].to_numpy(), REVIEW_STATES)], axis=1)
    return np.concatenate([X, cat], axis=1).astype(np.float32), fit


def raw_x0(s, XPR):
    """0-cell features: type one-hot + one block per type (zeros for other types)."""
    c0 = s["cells0"]
    n0 = len(c0)
    typ = c0["type"].to_numpy()
    k = c0["key"].str.split(":", n=1).str[1]
    blocks, cont, owner = [], [], []

    def add(mat, is_cont, typ_name=None):
        blocks.append(np.asarray(mat, np.float32))
        cont.extend([is_cont] * mat.shape[1]); owner.extend([typ_name] * mat.shape[1])

    add(onehot(typ, CELL0_TYPES), False)

    # PR block: the PR feature table (already scaled on train)
    b = np.zeros((n0, XPR.shape[1]), np.float32); b[s["pr_node"]] = XPR
    add(b, False)

    # commit block
    cm = s["cm"].drop_duplicates("sha").set_index(s["cm"].drop_duplicates("sha")["sha"].astype(str))
    nfiles = s["fc"].groupby(s["fc"]["sha"].astype(str))["file_key"].nunique()
    m = typ == "commit"; kk = k[m]
    b = np.zeros((n0, 5), np.float32)
    b[m, 0] = log1p(cm["commit_stats_additions"].reindex(kk).fillna(0))
    b[m, 1] = log1p(cm["commit_stats_deletions"].reindex(kk).fillna(0))
    b[m, 2] = log1p(cm["commit_stats_total"].reindex(kk).fillna(0))
    b[m, 3] = log1p(nfiles.reindex(kk).fillna(0))
    b[m, 4] = log1p(cm["message"].astype("string").str.len().reindex(kk).fillna(0))
    add(b, True, "commit")

    # file block
    m = typ == "file"
    fname = k.where(m).str.split("::", n=1).str[-1].fillna("")
    ext = fname.str.extract(r"\.([A-Za-z0-9]+)$")[0].str.lower()
    test = fname.str.contains(r"(?i)(?:^|/)(?:tests?|__tests__|spec)(?:/|$)|(?:_test|\.test|\.spec|test_)[^/]*$")
    b = np.concatenate([test.fillna(False).to_numpy()[:, None].astype(np.float32), onehot(ext, EXTS),
                        (~ext.isin(EXTS) & ext.notna()).to_numpy()[:, None]], axis=1)
    b[~m] = 0
    add(b, False)

    # review block
    m = typ == "review"; kk = k[m]
    fr = s["fr"].assign(rk=s["fr"]["review_id"].astype(str)).set_index("rk")
    g = s["frc"].groupby(s["frc"]["pull_request_review_id"].astype(str))
    b = np.zeros((n0, 3), np.float32); b[m] = onehot(fr["state"].reindex(kk).to_numpy(), REVIEW_STATES)
    add(b, False)
    b = np.zeros((n0, 3), np.float32)
    b[m, 0] = log1p(fr["body"].astype("string").str.len().reindex(kk).fillna(0))
    b[m, 1] = log1p(g.size().reindex(kk).fillna(0))
    b[m, 2] = log1p(g["path"].nunique().reindex(kk).fillna(0))
    add(b, True, "review")

    # comment block
    m = typ == "comment"; kk = k[m]
    frc = s["frc"].assign(ck=s["frc"]["id"].astype(str)).drop_duplicates("ck").set_index("ck")
    b = np.zeros((n0, 1), np.float32); b[m, 0] = frc["in_reply_to_id"].reindex(kk).notna().to_numpy()
    add(b, False)
    b = np.zeros((n0, 1), np.float32); b[m, 0] = log1p(frc["body"].astype("string").str.len().reindex(kk).fillna(0))
    add(b, True, "comment")

    # person block: roles in this complex + number of PRs they touch
    roles = pd.concat([
        pd.DataFrame({"p": "p:" + s["fr"]["reviewer"].astype(str), "pr": s["fr"]["pr_id"], "r": "reviewer"}),
        pd.DataFrame({"p": "p:" + s["frc"]["user_l"].astype(str), "pr": s["frc"]["pr_id"], "r": "commenter"}),
        pd.DataFrame({"p": "p:" + s["cm"]["author_l"].astype(str), "pr": s["cm"]["pr_id"], "r": "commit_author"}),
        pd.DataFrame({"p": "p:" + s["au"]["login_l"].astype(str), "pr": s["au"]["pr_id"], "r": "pr_author"}),
    ])
    m = typ == "person"; pk = c0["key"][m]
    b = np.zeros((n0, 5), np.float32)
    b[m, 0] = k[m].map(is_bot).to_numpy()
    for j, r in enumerate(["reviewer", "commenter", "commit_author", "pr_author"]):
        b[m, j + 1] = pk.isin(set(roles.loc[roles["r"] == r, "p"])).to_numpy()
    add(b, False)
    npr = roles.drop_duplicates(["p", "pr"]).groupby("p").size()
    b = np.zeros((n0, 1), np.float32); b[m, 0] = log1p(npr.reindex(pk).fillna(0))
    add(b, True, "person")

    # repository block: number of PRs from that repo in this complex
    m = typ == "repository"
    cnt = s["prs"]["repo_id"].astype(str).value_counts()
    b = np.zeros((n0, 1), np.float32); b[m, 0] = log1p(cnt.reindex(k[m]).fillna(0))
    add(b, True, "repository")

    return np.concatenate(blocks, axis=1), np.array(cont), np.array(owner, dtype=object), typ


def change_attrs(df):
    """Change status one-hot + log lines added/deleted (Commit-File 1-cells, C1 2-cells)."""
    has = df["status"].notna() if "status" in df else pd.Series(False, index=df.index)
    st = onehot(df["status"].where(has).to_numpy() if "status" in df else [None] * len(df), STATUSES)
    ad = log1p(df["add"].fillna(0)) if "add" in df else np.zeros(len(df), np.float32)
    de = log1p(df["dele"].fillna(0)) if "dele" in df else np.zeros(len(df), np.float32)
    return np.concatenate([st, np.stack([ad, de], axis=1)], axis=1)


class Scaler:
    def fit(self, X, mask):
        self.mask = mask
        self.mu = X[:, mask].mean(axis=0)
        self.sd = X[:, mask].std(axis=0) + 1e-6
        return self

    def __call__(self, X):
        X = X.copy()
        X[:, self.mask] = (X[:, self.mask] - self.mu) / self.sd
        return X


class TypeScaler:
    """Standardize each continuous 0-cell column using only the cells of the type that owns it;
    cells of other types keep 0 in that column."""
    def fit(self, X, cont, owner, typ):
        self.stats = {}
        for j in np.where(cont)[0]:
            rows = typ == owner[j]
            v = X[rows, j]
            mu = v.mean() if len(v) else 0.0
            sd = (v.std() if len(v) else 1.0) + 1e-6
            self.stats[j] = (owner[j], mu, sd)
        return self

    def __call__(self, X, typ):
        X = X.copy()
        for j, (t, mu, sd) in self.stats.items():
            rows = typ == t
            X[rows, j] = (X[rows, j] - mu) / sd
        return X


# --------------------------------------------------------------------------- verify
def verify_with_toponetx(s, n_cells2=300):
    """Rebuild part of the complex in TopoNetX and compare its incidence matrix (1->2) with ours."""
    from toponetx.classes import CombinatorialComplex
    B1, B2, M = s["B1"], s["B2"].tocsc(), s["M"].tocsc()
    S = np.arange(min(n_cells2, M.shape[1]))
    Eidx = np.unique(B2[:, S].nonzero()[0])
    cc = CombinatorialComplex()
    for e in Eidx:
        cc.add_cell(tuple(B1[:, e].nonzero()[0].tolist()), rank=1)
    for x in S:
        cc.add_cell(tuple(M[:, x].nonzero()[0].tolist()), rank=2)
    row, col, B2t = cc.incidence_matrix(1, 2, index=True)
    ours = {}
    for e in Eidx:
        f = frozenset(B1[:, e].nonzero()[0].tolist())
        ours[f] = frozenset(frozenset(M[:, x].nonzero()[0].tolist()) for x in S if B2[e, x] > 0)
    B2t = sp.csc_matrix(B2t)
    rows = {v: k for k, v in row.items()}; cols = {v: k for k, v in col.items()}
    theirs = {}
    for j in range(B2t.shape[1]):
        for i in B2t.indices[B2t.indptr[j]:B2t.indptr[j + 1]]:
            theirs.setdefault(frozenset(rows[i]), set()).add(frozenset(cols[j]))
    theirs = {k: frozenset(v) for k, v in theirs.items()}
    ok = ours == theirs
    print(f"[verify] TopoNetX incidence (1->2) on {len(S)} 2-cells / {len(Eidx)} 1-cells: "
          f"{'MATCH' if ok else 'MISMATCH'}")
    return ok


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--max-prs", type=int, default=0,
                    help="0 = all PRs (default); e.g. 12000 samples whole repos up to that many PRs")
    ap.add_argument("--a1", choices=["upper", "lower"], default="upper")
    ap.add_argument("--cap", type=int, default=20, help="A1: max neighbors per 1-cell per shared group")
    ap.add_argument("--cap-a2", type=int, default=3,
                    help="A2: max neighbors per 2-cell per shared 0-cell (all C1 cells of a PR share it)")
    ap.add_argument("--drop-bot-persons", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    t = load(find_data_dir(a.data_dir))
    pf = sample_repos(t["pf"], a.max_prs, a.seed)

    built = {}
    for split in SPLITS:
        prs = pf[pf["split_time"] == split].reset_index(drop=True)
        s = build_split(t, prs, a.a1, a.cap, a.cap_a2, a.drop_bot_persons, rng)
        built[split] = s
        print(f"[{split}] PRs={len(prs):,} 0-cells={s['B1'].shape[0]:,} 1-cells={s['B1'].shape[1]:,} "
              f"2-cells={s['B2'].shape[1]:,} | nnz B1={s['B1'].nnz:,} B2={s['B2'].nnz:,} "
              f"A0={s['A0'].nnz:,} A1={s['A1'].nnz:,} A2={s['A2'].nnz:,}")

    # every scaler is fit on the training complex
    _, prfit = pr_table(built["train"]["prs"])
    XPR = {sp_: pr_table(built[sp_]["prs"], fit=prfit)[0] for sp_ in SPLITS}
    raw0 = {sp_: raw_x0(built[sp_], XPR[sp_]) for sp_ in SPLITS}
    X0r, c0, own0, typ0 = raw0["train"]
    sc0 = TypeScaler().fit(X0r, c0, own0, typ0)
    ch1 = {sp_: change_attrs(built[sp_]["cells1"]) for sp_ in SPLITS}
    ch2 = {sp_: change_attrs(built[sp_]["cells2"]) for sp_ in SPLITS}
    cmask = np.array([False] * len(STATUSES) + [True, True])
    sc1, sc2 = Scaler().fit(ch1["train"], cmask), Scaler().fit(ch2["train"], cmask)

    meta = {"args": vars(a), "cell0_types": CELL0_TYPES, "cell1_types": CELL1_TYPES,
            "cell2_types": CELL2_TYPES, "splits": {}}
    for split in SPLITS:
        s = built[split]
        X0 = sc0(raw0[split][0], raw0[split][3])
        c1, c2 = s["cells1"], s["cells2"]
        # The two 0-cells of a 1-cell are always of different types, so their feature
        # blocks do not overlap: adding them keeps both (same as joining them).
        X1 = np.concatenate([onehot(c1["type"].to_numpy(), CELL1_TYPES), sc1(ch1[split]),
                             X0[c1["a"].to_numpy()] + X0[c1["b"].to_numpy()]], axis=1)
        # Likewise the three 0-cells of a 2-cell are of three different types.
        X2 = np.concatenate([onehot(c2["type"].to_numpy(), CELL2_TYPES), sc2(ch2[split]),
                             X0[c2["i1"].to_numpy()] + X0[c2["i2"].to_numpy()] + X0[c2["i3"].to_numpy()]],
                            axis=1)
        out = CC_DIR / split
        out.mkdir(parents=True, exist_ok=True)
        for name in ["B1", "B2", "A0", "A1", "A2", "M"]:
            save_sparse(out / f"{name}.npz", s[name])
        np.save(out / "X0.npy", X0.astype(np.float32)); np.save(out / "X1.npy", X1.astype(np.float32))
        np.save(out / "X2.npy", X2.astype(np.float32)); np.save(out / "XPR.npy", XPR[split])
        np.save(out / "y.npy", s["prs"]["label"].to_numpy(np.int64))
        np.save(out / "pr_id.npy", s["P"]); np.save(out / "pr_node.npy", s["pr_node"])
        s["cells0"].to_parquet(out / "cells0.parquet", index=False)
        c1[["a", "b", "type"]].rename(columns={"a": "u", "b": "v"}).to_parquet(out / "cells1.parquet", index=False)
        c2[["i1", "i2", "i3", "type"]].to_parquet(out / "cells2.parquet", index=False)
        cnt = lambda df: {k: int(v) for k, v in df["type"].value_counts().items()}  # noqa: E731
        meta["splits"][split] = {
            "n_prs": int(len(s["P"])), "merge_rate": float(s["prs"]["label"].mean()),
            "n0": int(X0.shape[0]), "n1": int(X1.shape[0]), "n2": int(X2.shape[0]),
            "d0": int(X0.shape[1]), "d1": int(X1.shape[1]), "d2": int(X2.shape[1]), "dPR": int(XPR[split].shape[1]),
            "cells0_by_type": cnt(s["cells0"]), "cells1_by_type": cnt(c1), "cells2_by_type": cnt(c2),
            "nnz": {k: int(s[k].nnz) for k in ["B1", "B2", "A0", "A1", "A2", "M"]},
            "1cells_in_no_2cell": int((np.asarray(s["B2"].sum(axis=1)).ravel() == 0).sum()),
        }
    (CC_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["splits"]["train"], indent=1))
    if a.verify:
        verify_with_toponetx(built["train"])
    print(f"\nDone -> {CC_DIR}/{{train,val,test}}/")


if __name__ == "__main__":
    main()
