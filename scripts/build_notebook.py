"""Generate the analysis notebook from the package entry points and reference evidence."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells = []

    def md(text):
        cells.append(nbformat.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbformat.v4.new_code_cell(text.strip()))

    md("""# Bank Marketing: Propensity Ranking Under Temporal Shift
**Karim Gimadiev** · Reproducible ML case study

Predict term-deposit subscription **before a call** and examine ensemble tuning under chronological distribution shift.

The narrative and headline numbers describe the recorded reference environment. CPU/compiler differences can change split ties; refit outputs report their own metrics and reference comparisons. The notebook defaults to a quick analysis of the committed evidence. Its calculations and figures are available immediately after installing the project. Set `REPRODUCE_EXPERIMENT=True` to refit the recorded-mode experiment; set `FRESH_SEARCH=True` as well to rerun all 270 tuning trials.

Setup from the repository root: `python -m pip install -e ".[notebook,dev]"`.
The same implementation is exposed through `python -m bank_marketing run`.""")
    code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display

from bank_marketing.cli import project_root, verify_assets
from bank_marketing.data import load_dataset
from bank_marketing.experiment import Experiment
from bank_marketing.metrics import metrics
from bank_marketing.plots import build_figures
from bank_marketing.validation import validate_run

PROJECT = project_root()
REPRODUCE_EXPERIMENT = False
FRESH_SEARCH = False
print(f"Verified {verify_assets(PROJECT)} source/reference assets.")""")
    md("""## 1. Task and feature availability
One row is a recorded contact. The target is observed subscription, encoded as yes=1. The sample is conditional on the bank's contact-selection policy.

The full additional UCI release has 41,188 contacts and 20 source predictors. `duration` is excluded because it becomes available after the prediction point. Planned channel/calendar/attempt count and released macro values are assumed available; macro publication lags need separate verification for deployment.

Preprocessing fits numeric medians and category vocabularies inside each training prefix. Unknown categories remain explicit; unseen categories map to zero one-hot blocks. `pdays_recorded` encodes exactly `pdays != 999`, while `previous > 0` defines a separate count-based history group.""")
    code("""raw, X, y, groups, dev, test = load_dataset(PROJECT / 'data/bank-additional-full.csv')
summary = pd.DataFrame({
    'partition': ['development', 'holdout'],
    'rows': [len(dev), len(test)],
    'positives': [int(y[dev].sum()), int(y[test].sum())],
    'prevalence': [y[dev].mean(), y[test].mean()],
})
display(summary)
display(raw.head())
print(f"Model inputs: {X.shape[1]} raw columns after feature construction.")""")
    md("""## 2. Chronological evaluation
Development contains the first 32,900 rows, followed by a 50-contact unused boundary gap and 8,238 later holdout rows. Every internal fit uses an earlier prefix, a gap and a later validation window. Exact predictor tuples recurring in validation are purged from earlier training.

Three tuning windows use 5,264 validation rows each. Two shifted schemes provide six common windows of 3,948 rows. Their 23,688 appearances cover 13,818 unique observations inside the tuning-validation union. These are dependent boundary/history checks. Window SD is descriptive.

The chosen configuration and pooled scheme-A F1 threshold are persisted before holdout scoring. Post-assessment sensitivity keeps them fixed.""")
    code("""display(pd.read_csv(PROJECT / 'results/fold_summary.csv'))
display(Image(filename=str(PROJECT / 'docs/assets/protocol.png')))""")
    md("""## 3. Models and equal-budget search
Baseline: Gini tree, depth 3, minimum leaf 20. Ensembles: Random Forest (bootstrap/feature averaging), AdaBoost SAMME (observation reweighting), and Histogram Gradient Boosting (log-loss derivative corrections).

Each family receives 30 trials under sampler seeds 17,43,91: 270 trials and 810 tuning fits. Trial0 is the exact reference; 10 startup completions include it and 9 random proposals, followed by 20 adaptive TPE trials. Independent TPE uses 24 internal candidates. All folds complete under NopPruner; HGB early stopping is disabled. Model seed271 is fixed.

Parameter types, scales, branches and interactions are documented in [methodology](../docs/methodology.md). Each ensemble's exact reference is included in its search space.""")
    code("""studies = json.loads((PROJECT / 'results/all_studies.json').read_text())
display(pd.DataFrame([
    {'family': s['family'], 'sampler_seed': s['seed'], 'trials': len(s['trials']),
     'best_zero_based_trial': s['best_trial'], 'best_tuning_ap': s['best_ap']}
    for s in studies
]))
display(Image(filename=str(PROJECT / 'docs/assets/search_stability.png')))""")
    md("""## 4. Reproduce or inspect the recorded evidence
Recorded mode restores the 9 studies and refits all 292 downstream models. Fresh mode also regenerates every search trial. Both have 1,102 fit records. Run artifacts are isolated from the committed reference tables.

The quick default path recomputes numerical/semantic checks against recorded predictions. The refit path also validates a newly generated model artifact. Bootstrap draws and permutations add prediction work beyond the fit count.""")
    code("""if REPRODUCE_EXPERIMENT:
    experiment = Experiment(PROJECT, PROJECT / 'outputs/notebook', fresh_search=FRESH_SEARCH)
    experiment.run()
    build_figures(experiment.root)
    analysis_root = experiment.root
    checks = validate_run(analysis_root, strict_reference=False)
else:
    analysis_root = PROJECT
    checks = validate_run(PROJECT, check_model=False, save=False)

R = analysis_root / 'results'
print(f"{checks['count']} numerical and semantic checks passed.")""")
    md("""## 5. Development comparison and capacity
All13 configurations use the same six common windows. The compact table displays baseline, references and each family's best common-window tuned representative. This additional development selection adds optimism.

The RF reference almost memorizes its training rows. Restricting depth and leaf support reduces local flexibility. Distribution changes also contribute to train/forward differences. The selected mean AUC is .5019 and AP exceeds window prevalence in3/6 contexts: gains are limited and uneven.""")
    code("""display(pd.read_csv(R / 'comparison.csv'))
display(pd.read_csv(R / 'paired_tuning_effects.csv'))
selection = json.loads((R / 'final_selection.json').read_text())
display(selection['selected'])
print('Development threshold:', selection['threshold'])
display(Image(filename=str(PROJECT / 'docs/assets/comparison.png')))""")
    md("""## 6. Estimator randomness and protocol sensitivity
The selected RF and HGB runner-up cross ten estimator seeds with six windows:120 fits. RF leads46/60 matched comparisons with mean AP difference+.01914.

Development-only post-assessment sensitivity checks gaps0/50/200, window lengths10%/12%/14%, and purge off using three fixed configurations. Of108 evaluations,18 are reused and90 require fresh fits. Alternative lengths favor HGB, qualifying the model ranking. At lag50,85.4% of pairs retain the full macro tuple; the gap supplies limited adjacency separation.""")
    code("""seed_checks = json.loads((R / 'training_randomness_summary.json').read_text())
display({key: seed_checks[key] for key in ['selected_wins', 'pairs', 'mean_matched_delta']})
display(pd.read_csv(R / 'protocol_sensitivity.csv'))
display(Image(filename=str(PROJECT / 'docs/assets/protocol_sensitivity.png')))""")
    md("""## 7. Holdout metrics, operating point and capacity
The final fit uses32,899 development rows after one exact-tuple exclusion. The8,238-row holdout has2,540 positives. AP is interpreted against its30.83% prevalence; AUC evaluates pair ranking, and Brier/log loss evaluate probability quality.

The decision threshold comes from development F1. Top20% ranking is a separate retrospective capacity rule. Actual business impact requires specified costs, a realistic decision pool/horizon and intervention evidence.""")
    code("""predictions = pd.read_csv(R / 'test_predictions.csv')
final = json.loads((R / 'final_test_metrics.json').read_text())
recomputed = metrics(predictions['target'].to_numpy(), predictions['probability'].to_numpy())
display(pd.Series(recomputed, name='recomputed_holdout'))
display(pd.Series(final['development_threshold'], name='fixed_threshold'))
display(pd.Series(final['top20'], name='top_20_percent'))
display(Image(filename=str(PROJECT / 'docs/assets/final_assessment.png')))""")
    md("""## 8. History semantics and subgroup errors
Recorded interval and positive prior-contact count define different overlapping groups. The99.8% recall belongs to `pdays != 999`. Count-based `previous > 0` has recall72.6%. There are2,009 holdout rows combining positive previous count and sentinel interval.

The released metadata leave the recording mechanism unresolved. Subgroup sample sizes and prevalences matter when interpreting AP and precision. Permutation importance describes predictive association, with correlated features able to substitute information.""")
    code("""display(pd.read_csv(R / 'history_audit.csv'))
display(pd.read_csv(R / 'test_slices.csv'))
display(pd.read_csv(R / 'largest_test_errors.csv').head())
display(pd.read_csv(R / 'permutation_importance.csv').head(7))""")
    md("""## 9. Probability quality, drift and uncertainty
Mean holdout p=.1243 versus prevalence=.3083 indicates substantial underprediction. A training-prior constant gives Brier.2731, while an after-the-fact test-prevalence constant gives.2133. The latter uses known outcomes and serves as a descriptive reference.

The central block100 bootstrap interval for AP is[.4172,.5008]. Lengths50/100/250 expose sensitivity to dependence scale. Intervals condition on this model/era and omit retraining/search uncertainty. Source-row counts have variable calendar duration.""")
    code("""display(pd.Series({
    'development_prevalence': y[dev].mean(),
    'holdout_prevalence': final['prevalence'],
    'mean_holdout_probability': final['mean_probability'],
    'model_brier': final['brier'],
    'training_prior_brier': final['training_prior_reference']['brier'],
    'after_the_fact_test_prior_brier': final['test_prevalence_reference_brier'],
}))
display(pd.read_csv(R / 'bootstrap_intervals.csv'))
display(pd.read_csv(R / 'macro_shift.csv'))
display(Image(filename=str(PROJECT / 'docs/assets/macro_regimes.png')))""")
    md("""## 10. Conclusions and next evaluation
Tuning improves mean development AP modestly, with uneven forward discrimination. The later holdout shows moderate ranking and substantial probability underprediction. The ranking of fixed candidates depends on window design.

A stronger next experiment would use a new dated cohort with client IDs and point-in-time features, a separate calibration interval, explicit business costs and a newly protected future holdout.

**Sources:** [UCI Bank Marketing](https://doi.org/10.24432/C5K306), [scikit-learn1.7](https://scikit-learn.org/1.7/), [Optuna4.5](https://optuna.readthedocs.io/en/v4.5.0/). Additional references and usage boundaries are in [docs](../docs/references.md).

AI assistance supported implementation, documentation and review. Responsibility for design, correctness and interpretation remains with the author.""")
    # Keep ordinary prose readable around numerical values.
    import re

    for cell in cells:
        if cell.cell_type == "markdown":
            cell.source = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", cell.source)
            cell.source = cell.source.replace("scikit-learn 1.7", "scikit-learn 1.7").replace(
                "v 4.5.0", "v4.5.0"
            )
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
            "authors": [{"name": "Karim Gimadiev"}],
        },
    )
    path = ROOT / "notebooks/bank_marketing.ipynb"
    nbformat.write(nb, path)
    print("Notebook generated:", path.name)


if __name__ == "__main__":
    main()
