# Combinatorial complex, models and evaluation

Code for steps 5–9 of the project: building the rank-2 combinatorial complex (CC) from the
processed AIDev data (2-cell design C1–C6 proposed by the group), training the attention-based CCNN and the five baselines from the
abstract, and producing one results table.

Task: predict whether an AI-authored PR is merged (1) or closed without merging (0), using only
information available at the first human review.

## Files

| File | What it does |
|---|---|
| `common.py` | Paths, bot list, metrics, timing/memory helpers |
| `05_build_cc.py` | Builds the CC (cells, B1, B2, A0, A1, A2, features), one per time split |
| `06_tabular_baselines.py` | Logistic Regression, LightGBM |
| `07_graph_baselines.py` | GraphSAGE, GAT, HGNN (PyTorch Geometric) |
| `08_ccnn.py` | Attention CCNN (TopoModelX HMC) and the two ablations |
| `hoa_sparse.py` | Fix for TopoModelX's HMC so it fits in memory (see "TopoModelX patch") |
| `09_run_all.py` | Runs everything and writes `results/results_table.md` |

## Setup

Put these files in the repo folder, next to the `data/` folder. Then:

```bash
pip install -r requirements_cc.txt
pip install topomodelx --no-deps
```

On Windows and macOS, `pip install torch` gives the CPU build. On Linux without a GPU, use
`pip install torch --index-url https://download.pytorch.org/whl/cpu` to avoid ~3 GB of CUDA files.

`--no-deps` is needed because TopoModelX 0.0.1 lists `numpy<2` as a requirement, which
conflicts with pyarrow. It runs fine with NumPy 2.

The parquet files in the repo are stored with Git LFS. After cloning, run `git lfs pull` so the
real files are downloaded instead of small pointer files.

## Run

```bash
python 05_build_cc.py --verify          # build the CC (default: all 87,487 PRs)
python 09_run_all.py --seeds 0 1 2 3 4  # all models, 5 seeds
```

Results: `results/results_table.md` (mean ± std over seeds), `results/all_runs.csv` (every run).

The neural models (GraphSAGE, GAT, HGNN, CCNN) use a GPU automatically if PyTorch can see one
(`--device cuda` / `--device cpu` to force). GPU memory is recorded as `gpu_peak_memory_mb` in
`results/all_runs.csv`.

Useful options:
- `05_build_cc.py --max-prs 12000` samples whole repositories up to 12,000 PRs, for machines with less memory.
- `05_build_cc.py --a1 lower` uses "1-cells sharing a 0-cell" for A1 instead of "1-cells in the same 2-cell".
- `05_build_cc.py --cap 20 --cap-a2 3` set the neighbor caps for A1 and A2 (memory).
- `05_build_cc.py --drop-bot-persons` leaves bot accounts out of the person 0-cells.
- `09_run_all.py --only ccnn hgnn` runs a subset; `--table-only` rebuilds the table.

## The complex

**0-cells** (7 types)

| Type | Source | Features |
|---|---|---|
| PR | `pr_features` | the PR feature table (text statistics, timing, first-review summary, commit/file counts, timeline counts, agent) |
| commit | `commits_at_cutoff` | log lines added / deleted / total, files touched, message length |
| file | `file_changes_at_cutoff` (`repo_id::filename`) | test-file flag, file extension (one-hot) |
| review | `first_review` | state (approved / changes requested / commented), body length, inline comments, files commented |
| person | reviewer, comment authors, commit authors, PR author | bot flag, role flags (reviewer, commenter, commit author, PR author), number of PRs in the complex |
| comment | `first_review_comments` | body length, reply flag |
| repository | `repo_id` | number of PRs from the repository in the complex |

Bot accounts are kept as person 0-cells, because C5 and C6 need the commit and PR authors and
those are usually agent accounts (Copilot authors 39,305 PRs). `--drop-bot-persons` removes them,
together with the 1-cells and 2-cells that use them.

**1-cells** (11 types): PR–Commit, Commit–File, PR–Review, Review–Person, Review–Comment,
Comment–Person, Comment–Commit, Comment–File, Commit–Person, PR–Person (author), PR–Repository.
Comment–Commit uses the commit the comment was originally posted on, and only if that commit is
one of the PR's commits at the cutoff. Comment–File is used only if the file is one of the PR's
changed files. Features: type one-hot, the two 0-cells' features, and for Commit–File the change
status and lines added/deleted.

**2-cells** (6 types, three 0-cells each)

| ID | 2-cell | Built from |
|---|---|---|
| C1 | PR–Commit–File | each changed file of each commit at the cutoff |
| C2 | PR–Review–Person | the first human review and its reviewer |
| C3 | Review–Comment–Person | each inline comment of that review and its author |
| C4 | Comment–Commit–File | each inline comment with both its commit and its file known |
| C5 | PR–Commit–Person | each commit and its author |
| C6 | PR–Repository–Person | the PR, its repository and its author |

Features: type one-hot, the three 0-cells' features, and for C1 the change status and lines
added/deleted. The 0-cells of a 1-cell (2) or a 2-cell (3) are always of different types, so their
feature blocks do not overlap; adding them keeps all of them, the same as joining them.

**Matrices** (definitions from "Beyond Flat Models", Section II-B)

- `B1[v, e] = 1` if 0-cell v is in 1-cell e. `B2[e, x] = 1` if 1-cell e ⊂ 2-cell x, i.e. both of
  its 0-cells are in x. For example C1 contains PR–Commit and Commit–File.
- Some 1-cells are in no 2-cell (e.g. a Comment–Commit link when the comment's file is not one of
  the PR's files). A combinatorial complex allows this; `meta.json` reports how many.
- `A0`: 0-cells joined by a 1-cell. `A1`: 1-cells in the same 2-cell (`--a1 upper`, default) or
  sharing a 0-cell (`--a1 lower`). `A2`: 2-cells sharing a 0-cell.
- All C1 cells of a PR share the PR 0-cell, so A2 would be dense. Inside each shared 0-cell, a
  2-cell is linked to at most `--cap-a2` (default 3) random other 2-cells. A1 uses `--cap` (default 20).
- `--verify` rebuilds part of the training complex in TopoNetX and checks that its incidence
  matrix (1-cells to 2-cells) equals ours.

**Leakage**: all inputs come from the snapshot at the first human review. A separate complex is
built for train, val and test (`split_time`), so a PR never exchanges messages with PRs from
another split, and all scalers are fit on the training complex. Within a split, PRs that share a
reviewer, file, repository or author do exchange messages regardless of date. Those messages carry
only the other PRs' pre-review features, never labels.

## Models

Each PR is a 0-cell, so every model predicts at the PR 0-cell.

| Model | Input |
|---|---|
| Logistic Regression, LightGBM | PR feature table |
| GraphSAGE, GAT | The 0/1-cell graph: nodes = 0-cells, edges = 1-cells; prediction at PR nodes |
| HGNN | Hypergraph: nodes = 0-cells, one hyperedge per 2-cell (C1–C6), no 1-cells; prediction at PR nodes |
| CCNN | Full CC; two HOA layers (32 hidden, 64 output, as in HAID); read-out = the PR 0-cell's output + the mean output of the 2-cells containing the PR (C1, C2, C5, C6) |
| CCNN, no 2-cells (ablation) | Ranks 0–1 only (B2, A2 removed); read-out = PR 0-cell |
| CCNN, rank-0 read-out (ablation) | Full CC; read-out = PR 0-cell only (2-cells still pass messages to it) |

Neural models: full-batch training with Adam (lr 5e-3, weight decay 1e-5, as in HAID), early
stopping on validation loss. No class weighting, so the probabilities stay calibrated.

## Metrics

78,686 of 87,487 PRs (89.9%) are merged, so a model that always says "merged" already looks
good on accuracy. The table therefore reports:

- AUROC; average precision for both classes (AP merged, AP closed)
- precision, recall and F1 for the **closed** class, plus macro-F1, at a threshold chosen on
  the validation set (maximum macro-F1)
- calibration: Brier score and expected calibration error (10 bins)
- training time and peak memory, each model in its own process

## TopoModelX patch

TopoModelX 0.0.1's HMC layer cannot run on a complex of our size as published:

1. Every same-rank attention block builds a dense identity matrix, `torch.eye(n)`. With 187,000
   0-cells that is about 140 GB.
2. Attention weights are stored in sparse matrices and multiplied with `torch.mm` /
   `torch.sparse.mm`. Because those weights need gradients, the backward pass builds a dense
   (n_target × n_source) matrix. For B2 at 12,000 PRs that is 326,000 × 12,000 floats (15.6 GB).
3. Indices are converted to Python lists on every call, which is slow.

`hoa_sparse.py` rewrites the two attention blocks (HBS, HBNS) with gather/scatter over the list of
connections, so memory grows with the number of connections. The formulas are the same as
TopoModelX's. `tests/test_hoa_patch.py` runs the original and the patched layer with the same weights
on a small complex: outputs agree to 3e-6 and gradients to 2e-5 (relative), which is float32 rounding.
The patch is applied by importing `hoa_sparse` before HMC (08_ccnn.py does this).

Memory: on the real data, a 9,679-PR sample (`--max-prs 12000`) gave 107,000 0-cells, 220,000
1-cells and 188,000 2-cells in the training complex, and the CCNN peaked at 3.9 GB of RAM on CPU.
The default (all 87,487 PRs) is about nine times larger, roughly 30–35 GB, so it needs a GPU with
40 GB or more (e.g. A100) or a machine with that much RAM. On a laptop, use `--max-prs 12000`
(about 4 GB) or `--max-prs 25000` (about 10 GB). These are estimates scaled from the sample run.

## Tests

- `python tests/test_hoa_patch.py`: patched vs. original TopoModelX (outputs and gradients).
- `python tests/stress_ccnn.py`: time and memory at a chosen complex size, no data needed.
- `05_build_cc.py --verify`: our B2 vs. TopoNetX's incidence matrix on part of the real complex.

All scripts were run end to end on mock data with the same tables and columns as `data/`. The mock
labels are random, so mock scores mean nothing; real results come from running on the repo data.
