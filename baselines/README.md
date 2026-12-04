# Baselines (Member 3): Logistic Regression, LightGBM, GraphSAGE

Predicting whether an AI-authored PR is **merged (1) or closed without merge (0)** at its first human
review. Everything here follows the final report's baseline spec (Sec. V-E and VI):

- **Logistic Regression and LightGBM** use the report's 53 PR-level features (`data/pr_features.parquet`).
  - Preprocessing is identical to the PR 0-cells in `ccproj/05_build_cc.py`: log1p for counts, median
    imputation, standardisation fit on the training partition, one-hot agent and first-review state
    (60 columns).
  - Both splits (chronological and repository-disjoint), 5 seeds, hyper-parameters chosen by validation
    AP (closed).
  - The script reads only `data/`, so it runs on any branch.
- **GraphSAGE (side result)** runs on the pairwise graph of the complex on the `2-cells` branch, where each
  PR is a 2-cell. The report's GraphSAGE/GAT rows compare against the CC model, so they must come from
  the CC model's own complex (`ccproj/` on `main`).

**Paste-ready rows for report Tables IX, XI, XIII and XIV:**
[`results/tabular/report_tables.md`](results/tabular/report_tables.md)

## Results (test split, all 87,487 PRs)

**Chronological split** (13,123 test PRs, 6.8% closed)

| Model | AUROC | AP (closed) | F1 (closed) | ECE | Brier | Time / run | Peak RAM |
|---|---|---|---|---|---|---|---|
| Majority class | 0.500 | 0.068 | 0.000 | 0.043 | 0.066 | – | – |
| Logistic Regression | 0.801 | 0.297 | 0.347 | 0.027 | 0.057 | 0.2 s | 0.4 GB |
| **LightGBM** | **0.813 ± 0.001** | **0.317 ± 0.003** | **0.365 ± 0.007** | 0.027 | 0.056 | 3 s | 0.5 GB |
| GraphSAGE (side result, `2-cells` complex) | 0.808 ± 0.001 | 0.305 ± 0.003 | 0.356 ± 0.004 | 0.034 | 0.058 | 23 min | 6.0 GB |

**Repository-disjoint split** (13,139 test PRs, 9.5% closed)

| Model | AUROC | AP (closed) | F1 (closed) |
|---|---|---|---|
| Majority class | 0.500 | 0.095 | 0.000 |
| Logistic Regression | 0.799 | 0.321 | 0.370 |
| **LightGBM** | **0.803 ± 0.002** | **0.345 ± 0.003** | **0.386 ± 0.007** |

- LightGBM: mean ± std over 5 seeds. Logistic Regression is deterministic (1 run). GraphSAGE: 3 seeds.
- F1 (closed) uses the threshold that maximises validation macro-F1.
- Times are on a 2-core CPU with no GPU.
- All runs, both splits and every metric: [`results/baseline_comparison.md`](results/baseline_comparison.md)
  and `results/tabular/metrics.csv`.

**Findings**
- LightGBM is the strongest baseline on both splits. That's the bar for the CC model: 0.813 AUROC and
  0.317 AP (closed) on the chronological split.
- The baselines generalise to unseen repositories (RQ4): AUROC drops by about 0.01. AP (closed) is higher
  there only because closed PRs are more common in that test set (9.5% vs 6.8%).
- The first-review verdict is the strongest single signal. On the `2-cells` complex, message passing over
  the pairwise graph adds nothing over the PR features at full scale (GraphSAGE 0.808 vs LightGBM 0.813).

**Class weighting.** The report's text says Logistic Regression uses class-balanced weights. We report it
**unweighted** to match `ccproj` (which uses no class weights) and to keep probabilities calibrated.
The class-balanced version scores about the same on ranking (0.803 AUROC / 0.287 AP) but has
ECE 0.286 vs 0.027. It is included as an extra row in `results/tabular/`.
`python baselines/train_tabular_baselines.py --lr-class-weight balanced` makes it the main row instead.

## Files

| File | What it does |
|---|---|
| `train_tabular_baselines.py` | Logistic Regression, LightGBM and the majority-class row; both splits; writes `results/tabular/` |
| `train_graphsage_1cells.py` | GraphSAGE on the 0-/1-cells of the `2-cells`-branch complex |
| `summarize_baselines.py` | Collects all runs into `results/baseline_comparison.csv` / `.md` |
| `requirements.txt` | Python packages |

## Setup and reproduce (run from the repo root)

Needs Python 3.10+ and [Git LFS](https://git-lfs.com) (the data files are stored in LFS).

```bash
git lfs pull                                   # real data files instead of LFS pointers
python -m venv .venv
source .venv/bin/activate                      # Windows: .venv\Scripts\activate
pip install -r baselines/requirements.txt

python baselines/train_tabular_baselines.py    # ~1.5 min, both splits, 5 seeds
python baselines/summarize_baselines.py

# GraphSAGE side result (branch 2-cells only: needs data/cc and cc/build_cc_entity.py)
python baselines/train_graphsage_1cells.py --cc-dir data/cc/entity_prs-12000_seed-0      # ~5 min
python cc/build_cc_entity.py --max-prs all --a1 none                                     # ~1 min, 4.5 GB
python baselines/train_graphsage_1cells.py --cc-dir data/cc/entity_prs-all_seed-0        # ~1 h on CPU, 6 GB
```

The tabular script needs only numpy, pandas, pyarrow, scikit-learn and lightgbm. GraphSAGE also needs
torch.

## Protocol

- **Splits:** `split_time` and `split_repo` from `data/splits.parquet` (70/15/15).
  - Chronological: 61,241 / 13,123 / 13,123.
  - Repository-disjoint: 61,232 / 13,116 / 13,139.
- **No test leakage:** every preprocessing statistic is fit on the training partition. Hyper-parameters
  and thresholds use validation only. Test is scored once.
- **Logistic Regression:** L2 penalty; C ∈ {0.001, 0.01, 0.1, 1, 10}.
- **LightGBM:**
  - Grid: learning rate ∈ {0.03, 0.1} × num_leaves ∈ {15, 31, 63} × min_child_samples ∈ {20, 100}.
  - Fixed: subsample 0.8, colsample 0.8, λ = 1.
  - Trees: early stopping on validation AUROC (patience 100). The selected configuration is refit with
    5 seeds.
  - Selected values: `results/tabular/report_tables.md` (Table IX).
- **Metrics:**
  - AUROC; AP for both classes.
  - Precision, recall and F1 for the closed class, plus macro-F1, at the threshold that maximises
    validation macro-F1.
  - Brier, ECE (10 bins), training time, peak memory.
- **GraphSAGE:**
  - Mean aggregator, 2 layers, 64 hidden units, residual + LayerNorm, full-batch AdamW (lr 5e-3).
  - Early stopping on validation AUROC.
  - Each PR's prediction pools the embeddings of its own 0-cells, plus the PR features.

## Outputs

- `results/tabular/`:
  - `report_tables.md`
  - `metrics.csv` (every run, val + test)
  - `results.json` (settings, search spaces, selected values)
  - `test_predictions_<split>_<model>_seed<k>.csv` (`pr_id`, `y`, `p_merged`). Use these for ROC/PR
    curves, reliability diagrams (report Figs. 2–3) or paired comparisons with the CC model.
- `results/graphsage_*/`:
  - `results.json`, `metrics.csv`
  - `test_predictions_seed*.csv` (keyed by `cell2_id` of the `2-cells` complex)
