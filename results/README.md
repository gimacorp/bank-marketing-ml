# Reference experiment evidence

These committed tables allow result inspection and independent metric checks
without fitting models. Reruns write into a separate `outputs/` directory.

| Files | Evidence |
|---|---|
| `comparison.csv`, `all_configurations.csv` | Common-window baseline/ensemble comparison |
| `trials.csv`, `trials.json`, `all_studies.json` | Full search configurations and outcomes |
| `fold_summary.csv`, `split_manifest.csv` | Chronological boundaries and feature groups |
| `stability_folds.csv`, `training_randomness.csv` | Window- and seed-level performance |
| `final_selection.json` | Development choice and threshold |
| `test_predictions.csv`, `final_test_metrics.json` | Holdout predictions and aggregate scores |
| `test_slices.csv`, `history_audit.csv`, `history_poutcome.csv` | Exact history conditions and error slices |
| `numeric_summary.csv`, `macro_shift.csv`, `fold_feature_support.csv` | Numeric support and temporal shift |
| `protocol_sensitivity*.csv`, `diagnostic_contract.json` | Fixed-candidate post-assessment diagnostics |
| `bootstrap_block_*.npy`, `bootstrap_intervals.csv` | Conditional resampling evidence |
| `fit_log.csv`, `timing.json` | Executed/restored fit accounting |

`numeric_summary.csv` uses `n` for the count of recorded values; `missing` is a
separate count. For `pdays`, sentinel 999 is masked before computing summaries.
All source-row ranges are zero-based and inclusive unless a file explicitly
states a different convention.
