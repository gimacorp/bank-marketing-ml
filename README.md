# Bank Marketing: Propensity Ranking Under Temporal Shift

[![CI](https://github.com/gimacorp/bank-marketing-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/gimacorp/bank-marketing-ml/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-245f57)](LICENSE)

A reproducible ML case study in **predicting subscription before a marketing call**, ranking contacts under a capacity limit, and checking whether tuned ensembles transfer to later observations.

The focus is the complete experiment: feature availability, chronological validation, equal-budget Optuna tuning, search/training randomness, probability quality, and an auditable holdout assessment.

**Author:** [Karim Gimadiev](https://github.com/gimacorp) · [Notebook](notebooks/bank_marketing.ipynb) · [Methodology](docs/methodology.md) · [Model card](docs/model-card.md) · [По-русски](README.ru.md)

## Results at a glance

The recorded reference Random Forest is evaluated on **8,238 later contacts** with a positive rate of **30.83%**. Tables below describe that recorded run.

| Holdout measure | Result | Interpretation |
|---|---:|---|
| Average precision | **0.4553** | Constant-score reference: 0.3083 on this holdout |
| ROC AUC | **0.6735** | Moderate positive/negative pair ranking |
| Brier score | **0.2405** | Training-prior constant: 0.2731; lower is better |
| Precision in top 20% | **54.37%** | 896 positives among 1,648 selected contacts |
| Positive capture in top 20% | **35.28%** | Retrospective contact prioritization |
| Top-20% lift | **1.76×** | Relative to the same holdout prevalence |

![Holdout precision-recall curve, probability reliability and confusion matrix](docs/assets/final_assessment.png)

**What matters beyond the headline score:** mean development AP is 0.1207 and mean development AUC is 0.5019. Forward performance is weak and varies by window. Mean holdout probability is 12.43% against an observed positive rate of 30.83%, indicating substantial underprediction. Alternative validation-window lengths favor the HGB runner-up. These findings constrain the interpretation of the selected model.

## The problem

A bank has limited contact capacity. Can pre-call information help order historically contacted clients by their likelihood of subscribing to a term deposit?

This is an **offline binary-classification and propensity-ranking problem** on public historical data. The analysis evaluates subscription among clients selected by the bank's observed targeting policy. Operational profit, incremental campaign uplift and an intervention policy would require additional data and an experimental design.

### Data and feature availability

- **Source:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), `bank-additional-full.csv`.
- **Size:** 41,188 contacts, 20 source predictors, binary target `y`.
- **Order:** May 2008–November 2010, as documented by UCI. Complete per-row dates and client identifiers are unavailable.
- **Leakage control:** `duration` is excluded because it becomes known after the call.
- **Preprocessing:** training-fold median imputation; explicit `unknown` categories; dense one-hot encoding with unseen-category handling.
- **History semantics:** `pdays_recorded` means exactly `pdays != 999`. The count-based condition `previous > 0` is analyzed separately. The data contain 2,009 holdout rows with positive `previous` and sentinel `pdays`.

The unmodified source CSV and dictionary are included for offline runs, with attribution and checksum verification. See [data provenance and license](data/README.md).

## Experiment design

```mermaid
flowchart LR
    A[Ordered source contacts] --> B[Development: 32,900 rows]
    B --> C[Fold-local preprocessing]
    C --> D[Three tuning windows]
    D --> E[Six common development windows]
    E --> F[Fix model and threshold]
    F --> G[Later holdout: 8,238 rows]
```

A 50-contact boundary gap separates development from holdout. Every internal training prefix precedes validation and uses the same gap. Exact pre-call feature tuples recurring in validation are removed from the earlier training side; equal tuples can represent different people.

| Component | Fixed design |
|---|---|
| Baseline | Decision tree: depth 3, minimum leaf 20 |
| Bagging | Random Forest |
| Boosting | AdaBoost SAMME; Histogram Gradient Boosting |
| Search | Optuna TPE; 30 trials × 3 sampler seeds per family |
| Total search budget | 270 trials; 810 three-window fit evaluations |
| Search seeds / model seed | 17, 43, 91 / 271 |
| Selection | Highest mean AP across six common forward windows |
| Estimator randomness | Selected model and runner-up × 10 seeds × 6 windows |
| Operating threshold | Maximum pooled scheme-A development F1, fixed before holdout |
| Uncertainty | 2,000 circular-block bootstrap draws at lengths 50, 100, 250 |

**Validation reuse is explicit.** The six development windows contain 23,688 appearances of 13,818 unique rows, all inside the tuning-validation union. Their scores describe dependent temporal-boundary and training-history sensitivity. The later holdout assesses the fixed development choice.

### Development comparison

| Configuration | Mean train AP | Mean validation AP | Window SD |
|---|---:|---:|---:|
| Shallow tree | 0.0800 | 0.0921 | 0.0509 |
| RF reference | 0.9945 | 0.0993 | 0.0512 |
| AdaBoost reference | 0.0773 | 0.0904 | 0.0546 |
| HGB reference | 0.4547 | 0.1019 | 0.0656 |
| **RF tuned, sampler seed 43** | **0.1210** | **0.1207** | **0.0882** |
| AdaBoost tuned, sampler seed 17 | 0.0971 | 0.1137 | 0.0920 |
| HGB tuned, sampler seed 43 | 0.1419 | 0.1166 | 0.0832 |

All entries use the same six windows; each tuned row is the family's common-window representative. [All 13 candidates](results/all_configurations.csv) and [all 270 trial outcomes](results/trials.csv) are available. AP is prevalence-sensitive, so development and holdout AP are interpreted with their own prevalence references.

![Common-window model comparison and paired tuning changes](docs/assets/comparison.png)

The selected forest has 200 trees, maximum depth 4, minimum leaf size 11, encoded-feature fraction 0.799057 and bootstrap draw fraction 0.604894. Mean paired tuning gains are limited and uneven: RF improves in 3 of 6 windows. Training-seed checks favor RF in 46 of 60 matched conditions; changing validation-window length can change the preferred model. See [protocol sensitivity](results/protocol_sensitivity.csv).

## Quick start

Use **Python 3.13**, the verified environment. The dependency range also permits Python 3.12; CI checks both versions.

```bash
git clone https://github.com/gimacorp/bank-marketing-ml.git
cd bank-marketing-ml
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebook,dev]"
python -m bank_marketing verify
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Package installation needs internet access; the source data, recorded studies and reference results are included in the checkout.

### Explore the notebook

```bash
jupyter lab notebooks/bank_marketing.ipynb
```

The notebook explains the data, protocol, model selection and holdout interpretation. Its default **Run All** verifies and explores the committed evidence. Set `REPRODUCE_EXPERIMENT=True` to recompute the recorded-mode experiment in `outputs/notebook/`; `FRESH_SEARCH=True` also regenerates the tuning studies. The computation cells use the package in `src/` as their single implementation source.

### Reproduce from the terminal

```bash
# Reuse the 9 recorded search studies and recompute every downstream evaluation.
python -m bank_marketing run --search-mode recorded --output-dir outputs/reproduction

# Regenerate all 270 Optuna trials, then recompute the same downstream evaluation.
python -m bank_marketing run --search-mode fresh --output-dir outputs/fresh

# Rebuild plots for an existing run.
python -m bank_marketing figures --run-dir outputs/reproduction
```

| Mode | Tuning-fit records | Fresh downstream fits | Total fit records |
|---|---:|---:|---:|
| `recorded` | 810 restored | 292 | 1,102 |
| `fresh` | 810 recomputed | 292 | 1,102 |

CPU/compiler differences can change tree split ties despite fixed seeds. Normal reruns compute their own development selection and scores, then write search/selection/prediction comparison files against the reference. Add `--strict-reference` to require exact reference-environment agreement.

The 292 downstream fits comprise 78 common-window evaluations, 120 estimator-seed evaluations, 3 importance fits, 1 final refit and 90 protocol-diagnostic fits. Recorded mode took approximately 7 minutes on the reference machine; runtime depends on hardware. Bootstrap draws and permutation predictions add computation beyond the fit count.

`verify` independently recomputes metrics, group definitions, chronology and reference consistency from the committed evidence. A full `run` additionally checks the newly trained model against its persisted probabilities. Exact reference checks target the pinned environment; diagnostic windows remain dependent.

## Repository map

```text
data/                 Unmodified UCI source CSV, dictionary and attribution
reference/            Recorded studies, frozen predictions and checksums
results/              Auditable reference tables and bootstrap arrays
notebooks/            Executable end-to-end analysis
src/bank_marketing/    Data, models, metrics, experiment runner, plots and validation
tests/                Protocol, semantic, metric and estimator regression checks
docs/                 Methodology, model card, references and figures
outputs/              Local rerun artifacts; excluded from Git
```

## Checks and automation

```bash
pytest
ruff check src tests scripts
ruff format --check src tests scripts
```

GitHub Actions checks formatting, tests, reference integrity, same-environment seeded repeatability and selected-model baseline performance on Python 3.12 and 3.13. A manual workflow option runs the full recorded-mode experiment. [Reproduction details](docs/reproducibility.md) describe what each check establishes.

## Boundaries and next experiments

- **Transfer:** a single bank and historical era; substantial prevalence and macroeconomic shifts.
- **Information:** missing client IDs/full timestamps and assumed availability of released macro indicators.
- **Selection:** adaptive development reuse, finite search budget and sensitivity to temporal-window design.
- **Probabilities:** underprediction; a new dated cohort with a separate calibration stage is the next evaluation priority.

The fifty-contact gap is a heuristic adjacency buffer. Post-assessment development-only sensitivity keeps model choice, threshold and holdout predictions fixed. [The model card](docs/model-card.md) covers subgroup behavior, uncertainty and intended use.

## Attribution

Dataset: Moro, Rita and Cortez, [UCI Bank Marketing](https://doi.org/10.24432/C5K306), **CC BY 4.0**. Project code and original documentation: **MIT**. Algorithm and library references are listed in [docs/references.md](docs/references.md).

AI assistance supported code implementation, documentation and review. The author remains responsible for methodological choices, correctness and interpretation.
