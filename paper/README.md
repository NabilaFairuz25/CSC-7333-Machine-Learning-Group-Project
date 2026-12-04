# Paper results

`make_paper_results.py` builds every results table and figure for the final report from the runs that
exist, and says what is still missing.

```bash
pip install pandas pyarrow numpy scikit-learn matplotlib
python paper/make_paper_results.py          # from the repo root
```

It reads:
- `baselines/results/`: Logistic Regression and LightGBM (both splits), plus the GraphSAGE side result.
- `results/*__seed*.json`: Abdulla's `ccproj` runs (GraphSAGE, GAT, HGNN, CC model, ablations). Put the
  JSON files there, or point to them with `--ccproj-results`.
- `cc_data/`: the complex built by `ccproj/05_build_cc.py`, used for Table X.

It writes `paper/output/`:

| File | Contents |
|---|---|
| `tables.md` | Key findings plus Tables IX–XIV, readable on GitHub |
| `tables.tex` | The same tables in LaTeX (IEEE style; needs `\usepackage{graphicx}`), ready to `\input` |
| `STATUS.md` | What is filled, what is missing and why, and the commands that fill it |
| `numbers.json` | Every number used, for writing the text |
| `fig2_roc_pr.*`, `fig3_calibration.*` | Figs. 2–3 for every model with saved per-PR predictions |

**How rows are chosen.** Every row of a table is scored on the same test PRs:
- **ccproj results on the full data:** the Logistic Regression and LightGBM rows come from
  `baselines/` (tuned to the report spec).
- **ccproj results on a sample:** all rows come from the sample, and the full-data baselines go in a
  separate reference table.

**Current output.** This was generated from what is in the repo now, which is the baselines only. Run the
script again once `ccproj` results exist; it overwrites everything in `paper/output/`.
