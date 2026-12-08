# Methodology

## Research question

How do hyperparameter tuning and regularization affect ensemble ranking,
probability quality and stability under chronological bank-marketing evaluation?

The target is observed term-deposit subscription (`yes=1`). The prediction point
is immediately before the recorded call. Historical contact selection determines
the population represented by the experiment.

## Feature boundary

`duration` is excluded because it becomes available after the current call.
Nineteen source predictors remain. `pdays_recorded = (pdays != 999)` adds one raw
model input; sentinel intervals become missing. Numeric medians and category
vocabularies are fitted in each training prefix. Unknown categories are explicit.
Unseen categories map to all-zero one-hot blocks. Empty numeric features remain
present (`keep_empty_features=True`). Trees use raw numeric units.

The interval flag and `previous > 0` have different observed meanings: 2,087
development and 2,009 holdout rows combine positive `previous` with sentinel
`pdays`. The cause is unresolved. Five of nine tuning/stability training prefixes
contain zero recorded intervals; unseen validation months reach 75.5% in one window.

## Chronological protocol

Source-row indices below are zero-based and inclusive.

| Partition | Source rows | Size |
|---|---|---:|
| Development | 0–32,899 | 32,900 |
| Boundary gap | 32,900–32,949 | 50 |
| Holdout | 32,950–41,187 | 8,238 |

Every tuning/validation fit uses an earlier expanding training prefix, a
50-contact gap and a later validation window. Training rows with a complete
pre-call predictor tuple matching validation are purged using feature hashes.
Duration and target are excluded from that key. Equal tuples can represent
different people; the rule is an exact-feature isolation precaution.

- Tuning: three validation windows of 5,264 rows (16% of development).
- Stability scheme A: three windows of 3,948 rows (12%).
- Scheme B: the same size, with endpoints shifted 1,974 rows earlier (6%).
- The first tuning history retains about 52% of development before its gap/purge.
  Each tuning validation window contains at least 288 positives.

The lengths balance available history, positive support and multiple periods.
They are heuristic choices. Sensitivity checks vary them explicitly.

**Development reuse:** six common windows contain 23,688 appearances of 13,818
unique observations. Every observation lies in the tuning-validation union.
Window SD is descriptive variation across dependent contexts. Reusing these
scores for final configuration selection adds adaptive optimism.

## Baseline and ensembles

| Method | Untuned reference | Mechanism |
|---|---|---|
| Tree | depth 3; minimum leaf 20 | Shallow interpretable baseline |
| RF | 100 trees; full depth; leaf 1; sqrt features; full bootstrap | Bootstrap and feature randomness with probability averaging |
| AdaBoost | 50 depth-1 trees; leaf 1; rate 1 | SAMME observation reweighting and weighted votes |
| HGB | 100 rounds; rate .1; 31 leaves; min leaf 20; L2=0; all features | Sequential log-loss gradient/Hessian corrections |

Model seed 271 is fixed during search and selection. RF uses `n_jobs=1`, Gini and
`class_weight=None`. HGB uses 255 histogram bins, one-hot inputs with
`categorical_features=None`, and `early_stopping=False`.

## Search spaces

| Family | Parameter | Domain | Type, scale and condition |
|---|---|---|---|
| RF | trees | 100, 200, 300 | Categorical integer |
| RF | depth | None, 4, 8, 12, 20 | Categorical |
| RF | minimum leaf | 1–64 | Integer, log |
| RF | feature mode | sqrt, fraction | Categorical |
| RF | feature fraction | .2–1 | Float, linear; fraction branch |
| RF | bootstrap fraction | .6–1 | Float, linear; bootstrap fixed True |
| AdaBoost | trees | 50, 100, 200 | Categorical integer |
| AdaBoost | weak depth | 1–3 | Integer, linear |
| AdaBoost | minimum leaf | 1–64 | Integer, log |
| AdaBoost | learning rate | .03–1 | Float, log |
| HGB | rounds | 50–250, step 50 | Discrete integer |
| HGB | learning rate | .02–.2 | Float, log |
| HGB | leaf cap | 7, 15, 31, 63 | Categorical integer |
| HGB | minimum leaf | 10–100 | Integer, log |
| HGB | L2 mode | zero, positive | Categorical |
| HGB | positive L2 | 1e-4–10 | Float, log; positive branch |
| HGB | feature fraction | .5–1 | Float, linear |

Smaller depth/leaf caps and larger minimum leaf support restrict local capacity.
Boosting learning rate interacts with the number of rounds. RF row/feature
fractions affect diversity and individual-tree strength. The explicit zero-L2
branch preserves the exact reference while allowing log sampling of positive
penalties. Search boundaries constrain claims when winners approach a limit.

Each family receives 30 trials under sampler seeds 17, 43 and 91. Trial zero is
the exact reference. Ten startup completions contain the reference and nine random
proposals, followed by 20 adaptive TPE trials. `multivariate=False` uses independent
parameter density models; `n_ei_candidates=24` controls internal proposals.
`NopPruner` completes all three folds. AdaBoost retains intrinsic SAMME termination.

The objective is arithmetic mean validation AP across the three tuning windows.
The full search uses 270 trials and 810 model fits. Equal trial budgets provide
equal search opportunities; runtime is recorded separately.

## Selection and stability

All nine study winners, three references and the tree baseline share six common
windows. Highest mean AP selects the final configuration; exact ties use ascending
label order. Each ensemble's best tuned representative supplies the compact
comparison table. The selected RF and distinct HGB runner-up also cross seeds
100–109 with all six windows: 120 fits and 60 matched comparisons.

The operating threshold maximizes pooled F1 on selected-model forward predictions
from scheme A (11,844 rows); the highest threshold resolves a tie. It is persisted
with the selected configuration before holdout prediction. Costs are unspecified,
so F1 provides an explicit operating compromise. Threshold .5 and top-20% capacity
ranking are complementary fixed summaries.

## Holdout and uncertainty

A final refit uses 32,899 development rows after one exact-tuple exclusion against
holdout predictors. AP is primary; ROC AUC evaluates pair ranking; Brier/log loss
evaluate probabilities. AP comparisons across periods account for prevalence.

Circular moving-block bootstrap resamples adjacent holdout rows with wrapping.
Each of block lengths 50, 100 and 250 uses 2,000 draws; percentile 2.5%/97.5%
quantiles define intervals. Length 100 is the central reported choice. Intervals
condition on the fitted model and observed era, assume approximate local
dependence/stationarity, and omit new training/search uncertainty.

## Post-assessment diagnostics

Fixed RF reference, selected RF and HGB runner-up configurations are checked on
development only: gaps 0/50/200; window sizes 10%/12%/14%; purge off. The shared
baseline condition reuses 18 scores; other conditions require 90 fits.
Configuration, threshold and holdout probabilities remain fixed. Descriptive
holdout history/macro summaries characterize the evaluated period.

Gap variants hold validation rows fixed. Window-length variants change periods,
prevalence and available history together. RF leads 4/6 conditions among the three
fixed candidates; alternative lengths favor HGB. At lag 50, 85.4% of development
pairs share all five macro indicators and target autocorrelation is .0743.
A contact-count gap supplies limited adjacency separation.

Permutation importance uses three development windows and five raw-column
shuffles. Correlated macro indicators can substitute information, limiting unique
feature attribution. The perturbation describes predictive association.
