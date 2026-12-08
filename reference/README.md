# Recorded search and frozen evaluation references

- `RF_*.json`, `AdaBoost_*.json`, `HGB_*.json`: all 9 studies, 270 trial
  configurations, fold scores, outcomes and search-fit logs.
- `final_selection.json`: fixed development configuration and F1 threshold.
- `test_predictions.csv`: frozen holdout source rows, targets and probabilities.
- `bootstrap_block_*.npy`: 2,000 AP/AUC draw pairs for each block length.
- `all_configurations.csv`: common-window ranking of all 13 candidates.
- `timing.json`: recorded complete-search computational ledger.
- `checksums.json`: SHA-256 identities of the source data and frozen references.

Recorded mode restores search studies and freshly recomputes downstream
models/evaluation. Fresh mode regenerates the search and checks the trial path
against these records when strict-reference mode is requested. Portable mode
reports the differences alongside the newly calculated evaluation. Reference probabilities are used to validate reproduction
after scoring; model choice and threshold are produced by development evaluation.

The final predictions describe one historical bank and period. New model choices
or deployment decisions require new protected evaluation data.
