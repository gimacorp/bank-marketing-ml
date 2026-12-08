# Model card

## Identity and intended use

- **Model:** Random Forest, `RF tuned s43`.
- **Author:** Karim Gimadiev.
- **Task:** pre-call subscription propensity and retrospective contact ranking.
- **Population:** contacts selected by one bank's observed historical targeting.
- **Evaluation era:** ordered public UCI full-additional contacts, 2008–2010.
- **Use:** reproducible offline analysis of tuning, regularization and temporal transfer.

Operational targeting requires current dated data, verified feature availability,
a defined client pool/horizon and an explicit utility function. Causal campaign
uplift requires intervention evidence and a suitable comparison group.

## Configuration

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| max_depth | 4 |
| min_samples_leaf | 11 |
| max_features after encoding | 0.7990572550930239 |
| max_samples | 0.6048937270528705 |
| bootstrap | True |
| random_state | 271 |
| decision threshold | 0.11580703688368288 |

Sampler seed 43 identifies the search trajectory. Model seed 271 controls estimator
randomness. The threshold is selected on pooled forward scheme-A development F1.

## Evidence

These values describe the recorded reference run. Portable reruns report their
own evaluation and numeric agreement with the reference; CPU/compiler-dependent
split ties can change probabilities despite fixed seeds.

| Measure | Value |
|---|---:|
| Mean development AP ± window SD | .1207 ± .0882 |
| Mean development ROC AUC | .5019 |
| AP above window prevalence | 3/6 contexts |
| Estimator-seed wins against HGB | 46/60 matched conditions |
| Holdout AP | .455343 |
| Holdout ROC AUC | .673532 |
| Holdout Brier / log loss | .240466 / .745580 |
| Holdout prevalence / mean probability | .308327 / .124324 |
| Central conditional 95% AP interval | [.4172, .5008] |

Development discrimination is weak and uneven. The later holdout has different
prevalence, client composition, macro regimes and a larger final training history.
These differences qualify comparisons of raw AP across periods.

At the fixed development threshold:

| | Predicted no | Predicted yes |
|---|---:|---:|
| Actual no | TN 4,880 | FP 818 |
| Actual yes | FN 1,441 | TP 1,099 |

Precision .5733; recall .4327; F1 .4932; selected fraction .2327.
Top 20% ranks select 1,648 contacts, capture 896 positives and yield lift 1.763×.

## History groups

| Exact group | n | Prevalence | AP | Recall at fixed threshold |
|---|---:|---:|---:|---:|
| pdays != 999 | 1,341 | .672 | .637 | .998 |
| pdays = 999 | 6,897 | .238 | .318 | .122 |
| previous > 0 | 3,350 | .391 | .549 | .726 |
| previous = 0 | 4,888 | .251 | .331 | .120 |

The 99.8% recall applies specifically to the recorded-interval group. Count-based
history includes 2,009 additional sentinel-interval rows. Groups overlap and differ
in composition. Age/channel slices are included in `results/test_slices.csv`.
These diagnostics characterize performance; a formal fairness assessment would
need an explicit intended use and additional design.

## Main limitations

1. One institution and historical period; client IDs and exact per-row dates are
   unavailable. Feature-tuple purging controls one form of repetition.
2. Macro publication lags are assumed. Holdout macro values often extend beyond
   development support; 98.5% of euribor3m values are outside the earlier range.
3. Tuning, candidate selection and threshold fitting adaptively reuse development.
   Six stability windows overlap and share training history.
4. Finite spaces/budgets and alternative window lengths affect the model ranking.
5. Mean probability substantially underestimates the holdout positive rate.
   A training-prior constant has Brier .2731; an after-the-fact test-prevalence
   constant has .2133. The latter is a descriptive diagnostic using known outcomes.
6. Block-bootstrap intervals omit retraining/search uncertainty and depend on local
   stationarity and block-length assumptions.

## Next evaluation

Collect a new chronological cohort with client identifiers and point-in-time
features. Reserve a separate calibration interval, specify business costs, assess
capacity policies on realistic decision batches, and protect a new future holdout.
Any revised model choice requires fresh assessment evidence.
