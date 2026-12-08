# Reproducing the experiment

## Environment

Use Python 3.13, then install the editable checkout with
`python -m pip install -e ".[notebook,dev]"`. Python 3.12 is also permitted by the
core dependency metadata and checked by CI. Core packages are pinned in
`pyproject.toml` and `requirements.txt`.

The raw CSV, dictionary, recorded studies, selected configuration, predictions and
bootstrap arrays are included. The Git checkout supplies the package and assets.
An internet connection is needed for initial package installation.

## Three useful paths

### 1. Verify the committed evidence

```bash
python -m bank_marketing verify
```

This checks 18 source/reference asset checksums and runs 117 numerical,
chronological and semantic checks. It recomputes AP/AUC/Brier/log loss, confusion
counts, threshold selection, subgroup definitions, validation reuse, search
budgets, conditional branches and bootstrap quantiles from the saved evidence.
This path performs metric calculations using recorded predictions and studies.

### 2. Recompute downstream evaluation

```bash
python -m bank_marketing run --search-mode recorded --output-dir outputs/reproduction
```

Nine recorded studies restore 270 trials and 810 tuning-fit records. The runner
then trains 292 fresh models: 78 common-window evaluations, 120 training-seed fits,
3 importance fits, 1 final refit and 90 protocol-diagnostic fits. It regenerates
holdout predictions and 6,000 bootstrap draws. Plot generation follows the
experiment. Portable validation checks 105 numerical/semantic invariants and reports 14
reference comparisons separately. `--strict-reference` additionally enforces all
14 comparisons, bringing the strict full-run total to 119 checks.

The local model artifact is generated in that run directory. The validation code
loads this newly written artifact to verify its feature schema and predictions.
The repository distributes source and evidence; model binaries remain local.

### 3. Recompute the entire search

```bash
python -m bank_marketing run --search-mode fresh --output-dir outputs/fresh
```

This actually reruns all 270 Optuna trials and all downstream evaluations: 1,102
fit records. Sampler/model seeds, folds, parameter types/scales/conditions and
selection rules are fixed. Reference comparison files record agreement of trial parameters, fold scores and
selected winners. `--strict-reference` enforces exact agreement for the reference
environment.

## Notebook behavior

The notebook opens in a quick analysis mode: Run All verifies the evidence,
recalculates lightweight diagnostics and displays the included results. Set
`REPRODUCE_EXPERIMENT=True` to execute the recorded-mode computation from the
notebook. Set `FRESH_SEARCH=True` as well to regenerate all tuning studies.
The notebook imports the same package used by the CLI.

## What repeatability means here

Seeds and pinned implementations target repeatable numerical results in the
reference environment. Wall time and OS/CPU metadata can change. Small numeric differences can change tied tree splits across CPU/compiler builds
and thereby change scores and thresholds. Normal runs produce their own valid
results and save `search_reference_comparison.json`,
`selection_reference_comparison.json` and `prediction_reference_comparison.json`.
The last file includes maximum/mean absolute score differences.
`--strict-reference` requires tight agreement with the recorded environment and
stops on a mismatch.

Exact repeatability on these observations establishes computational consistency.
External generalization requires a new cohort. Reference consistency assertions
and checksums verify the specified evidence; substantive validity also depends on
feature availability, chronological boundaries and correctly interpreted groups.

## Continuous integration

CI installs the package on Python 3.12 and 3.13, checks formatting and tests the
data/preprocessing protocol, search budget and parameter branches. Two selected-RF fits check same-environment seeded repeatability, probability
validity and performance against constant-score/prior baselines. The reference verifier checks the
committed tables. Full recorded-mode reproduction is available through the manual
workflow input; the routine push workflow keeps turnaround short.
