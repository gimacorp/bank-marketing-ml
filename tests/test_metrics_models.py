import json

import numpy as np
import optuna
import pytest
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from bank_marketing.data import make_preprocessor
from bank_marketing.experiment import Experiment
from bank_marketing.metrics import capacity_metrics, decision_metrics, metrics
from bank_marketing.models import REFERENCES, make_model, sample_params


def test_constant_score_and_operating_point():
    y = np.array([1, 0, 0, 1])
    p = np.full(4, 0.25)
    result = metrics(y, p)
    assert result["ap"] == 0.5 and result["auc"] == 0.5
    assert result["brier"] == 0.3125
    decision = decision_metrics(y, p, 0.25)
    assert (decision["tp"], decision["fp"], decision["fn"], decision["tn"]) == (2, 2, 0, 0)
    assert decision["recall"] == 1 and decision["precision"] == 0.5


def test_capacity_uses_deterministic_source_order_for_ties():
    result = capacity_metrics(np.array([0, 1, 1, 0, 1]), np.full(5, 0.5), fraction=0.4)
    assert result["selected_rows"] == 2
    assert result["positives"] == 1
    assert result["precision"] == 0.5


@pytest.mark.parametrize("family", ["RF", "AdaBoost", "HGB"])
def test_exact_reference_belongs_to_each_search_space(family):
    params = sample_params(optuna.trial.FixedTrial(REFERENCES[family]), family)
    assert params == REFERENCES[family]
    model = make_model(family, params)
    assert model.random_state == 271
    if family == "HGB":
        assert model.early_stopping is False and model.categorical_features is None


def test_conditional_parameter_branches():
    rf = {**REFERENCES["RF"], "feature_mode": "fraction", "feature_fraction": 0.7}
    assert sample_params(optuna.trial.FixedTrial(rf), "RF")["feature_fraction"] == 0.7
    hgb = {**REFERENCES["HGB"], "l2_mode": "positive", "l2_regularization": 0.01}
    assert sample_params(optuna.trial.FixedTrial(hgb), "HGB")["l2_regularization"] == 0.01


def test_fresh_search_budget_and_objective_use_only_supplied_tuning_windows(project, tmp_path):
    exp = Experiment(project, tmp_path / "budget", fresh_search=True)
    calls = []
    windows = [
        (f"tuning{k}", np.arange(10), np.arange(20 + k * 5, 25 + k * 5), 0) for k in range(3)
    ]

    def fake_fit(X, y, tr, va, family, params, seed, phase, label, fold):
        calls.append((tr.copy(), va.copy(), phase))
        return None, None, {"ap": 0.2, "seconds": 0.0}

    exp.fit_predict = fake_fit
    studies = exp.run_family("RF", None, None, windows)
    assert len(studies) == 3
    assert all(len(s["trials"]) == 30 for s in studies)
    assert len(calls) == 3 * 30 * 3
    assert all(s["best_trial"] == 0 for s in studies)
    assert all(np.isclose(t["ap"], 0.2) for s in studies for t in s["trials"])
    for index, (_, va, phase) in enumerate(calls):
        np.testing.assert_array_equal(va, windows[index % 3][2])
        assert phase == "tuning"


def test_selected_model_refit_is_seeded_and_exceeds_constant_baselines(project, dataset):
    _, X, y, groups, dev, test = dataset
    selection = json.loads((project / "reference/final_selection.json").read_text())
    train = dev[~np.isin(groups[dev], groups[test])]
    assert len(train) == 32899
    selected = selection["selected"]
    model = Pipeline(
        [
            ("preprocess", make_preprocessor(X)),
            ("model", make_model(selected["family"], selected["params"])),
        ]
    )
    with threadpool_limits(limits=1):
        model.fit(X.iloc[train], y[train])
        actual = model.predict_proba(X.iloc[test])[:, 1]
    repeated = Pipeline(
        [
            ("preprocess", make_preprocessor(X)),
            ("model", make_model(selected["family"], selected["params"])),
        ]
    )
    with threadpool_limits(limits=1):
        repeated.fit(X.iloc[train], y[train])
        repeated_p = repeated.predict_proba(X.iloc[test])[:, 1]
    np.testing.assert_allclose(actual, repeated_p, rtol=1e-12, atol=1e-14)
    assert np.isfinite(actual).all() and ((actual >= 0) & (actual <= 1)).all()
    scores = metrics(y[test], actual)
    baseline = metrics(y[test], np.full(len(test), y[train].mean()))
    assert scores["ap"] > baseline["ap"]
    assert scores["auc"] > 0.6
    assert scores["brier"] < baseline["brier"]


@pytest.mark.parametrize("strict", [False, True])
def test_reference_selection_differences_are_reported_and_strict_mode_enforces_them(
    project, tmp_path, strict
):
    exp = Experiment(project, tmp_path / str(strict), strict_reference=strict)
    changed = json.loads((project / "reference/final_selection.json").read_text())
    changed["threshold"] += 1e-6
    if strict:
        with pytest.raises(AssertionError, match="Strict reference selection"):
            exp.assert_frozen_selection(changed)
    else:
        exp.assert_frozen_selection(changed)
    comparison = json.loads((exp.results_dir / "selection_reference_comparison.json").read_text())
    assert comparison["selected_configuration_matches"]
    assert not comparison["threshold_matches"]
    assert comparison["threshold_delta"] > 0
