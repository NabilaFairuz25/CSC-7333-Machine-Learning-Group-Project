# Results status

Main tables: all 87,487 PRs (test: 13,123 PRs).

- ✅ Logistic Regression: deterministic, 1 run (baselines/)
- ✅ LightGBM: 5 of 5 seeds (baselines/)
- ❌ GraphSAGE: no results
- ❌ GAT: no results
- ❌ HGNN: no results
- ❌ CC model (ours): no results
- ✅ Repository-disjoint split: tabular baselines done; graph and CC models not supported by ccproj (chronological complexes only)
- ❌ Ablations: (1) 0/1-cells only ❌, (2) + code-change 2-cells (not implemented), (3) + review 2-cells (not implemented), (4) full model ❌, (5) shuffled 2-cells (not implemented), Extra: PR-only read-out (rank 0) ❌
- ❌ Table X coverage
- Figures: fig2_roc_pr.pdf, fig2_roc_pr.png, fig3_calibration.pdf, fig3_calibration.png; curves include Logistic Regression, LightGBM, GraphSAGE (2-cells-branch complex). ccproj does not save per-PR predictions, so its models cannot appear in Figs. 2-3 until it does. Fig. 4 (training curves): ccproj does not save per-epoch history.

Table X: no cc_data/ found. Build the complex (python ccproj/05_build_cc.py) and re-run.

## Commands that fill the gaps

```bash
python ccproj/05_build_cc.py                        # all PRs (needs the fixed builder, >8 GB RAM)
python ccproj/09_run_all.py --seeds 0 1 2 3 4       # baselines + CC model + ablations, 5 seeds
python baselines/train_tabular_baselines.py         # tabular baselines, both splits (~1.5 min)
python paper/make_paper_results.py                  # rebuild every table and figure
```

Commit `results/*.json` (small) so anyone can rebuild the tables without re-training.
