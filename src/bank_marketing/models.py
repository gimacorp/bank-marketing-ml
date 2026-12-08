"""Model factories and typed, conditional Optuna search spaces."""

import json

from sklearn.ensemble import (
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from .constants import MODEL_SEED

REFERENCES = {
    "RF": dict(
        n_estimators=100, max_depth=None, min_samples_leaf=1, feature_mode="sqrt", max_samples=1.0
    ),
    "AdaBoost": dict(n_estimators=50, learning_rate=1.0, weak_depth=1, min_samples_leaf=1),
    "HGB": dict(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_mode="zero",
        max_features=1.0,
    ),
}


def sample_params(trial, family):
    if family == "RF":
        p = dict(
            n_estimators=trial.suggest_categorical("n_estimators", [100, 200, 300]),
            max_depth=trial.suggest_categorical("max_depth", [None, 4, 8, 12, 20]),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 64, log=True),
            feature_mode=trial.suggest_categorical("feature_mode", ["sqrt", "fraction"]),
            max_samples=trial.suggest_float("max_samples", 0.6, 1.0),
        )
        if p["feature_mode"] == "fraction":
            p["feature_fraction"] = trial.suggest_float("feature_fraction", 0.2, 1.0)
    elif family == "AdaBoost":
        p = dict(
            n_estimators=trial.suggest_categorical("n_estimators", [50, 100, 200]),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 1.0, log=True),
            weak_depth=trial.suggest_int("weak_depth", 1, 3),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 64, log=True),
        )
    else:
        p = dict(
            max_iter=trial.suggest_int("max_iter", 50, 250, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            max_leaf_nodes=trial.suggest_categorical("max_leaf_nodes", [7, 15, 31, 63]),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 100, log=True),
            l2_mode=trial.suggest_categorical("l2_mode", ["zero", "positive"]),
            max_features=trial.suggest_float("max_features", 0.5, 1.0),
        )
        if p["l2_mode"] == "positive":
            p["l2_regularization"] = trial.suggest_float(
                "l2_regularization", 0.0001, 10.0, log=True
            )
    return p


def make_model(family, p, seed=MODEL_SEED):
    p = p.copy()
    if family == "Tree":
        return DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=seed)
    if family == "RF":
        mode = p.pop("feature_mode")
        frac = p.pop("feature_fraction", None)
        return RandomForestClassifier(
            **p,
            max_features="sqrt" if mode == "sqrt" else frac,
            bootstrap=True,
            criterion="gini",
            class_weight=None,
            n_jobs=1,
            random_state=seed,
        )
    if family == "AdaBoost":
        depth = p.pop("weak_depth")
        leaf = p.pop("min_samples_leaf")
        weak = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
        return AdaBoostClassifier(estimator=weak, **p, random_state=seed)
    mode = p.pop("l2_mode")
    l2 = p.pop("l2_regularization", 0.0)
    return HistGradientBoostingClassifier(
        **p,
        l2_regularization=l2,
        loss="log_loss",
        early_stopping=False,
        categorical_features=None,
        random_state=seed,
    )


def config_key(config):
    return config["family"] + "|" + json.dumps(config["params"], sort_keys=True)
