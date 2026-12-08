"""Independent numerical, chronological and semantic validation of run artifacts."""


def validate_run(root, *, check_model=True, save=True, strict_reference=True):
    """Independently verify numerical, semantic and information-boundary invariants."""
    import hashlib
    import json
    from pathlib import Path

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        log_loss,
        precision_recall_curve,
        roc_auc_score,
    )

    root = Path(root)
    R = root / "results"
    checks = []
    comparisons = []

    def load(name):
        return json.loads((R / name).read_text())

    def check(name, condition):
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    def compare(name, condition):
        comparisons.append({"comparison": name, "matches_reference": bool(condition)})
        if strict_reference:
            check(name, condition)

    def near(a, b):
        return bool(np.isclose(a, b, rtol=1e-11, atol=1e-13))

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    raw = pd.read_csv(root / "data/bank-additional-full.csv", sep=";")
    y = raw.y.eq("yes").astype(int).to_numpy()
    selection = load("final_selection.json")
    final = load("final_test_metrics.json")
    timing = load("timing.json")
    check(
        "raw data hash",
        digest(root / "data/bank-additional-full.csv")
        == "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8",
    )
    check("public dataset dimensions", raw.shape == (41188, 21))
    split = pd.read_csv(R / "split_manifest.csv")
    dev = split[split.partition == "development"].source_row.to_numpy()
    test = split[split.partition == "test"].source_row.to_numpy()
    check(
        "chronological protected split",
        len(dev) == 32900 and len(test) == 8238 and (dev.max() + 51 == test.min()),
    )
    groups = pd.util.hash_pandas_object(raw.drop(columns=["y", "duration"]), index=False).to_numpy()
    check(
        "label-free group manifest",
        np.array_equal(groups, split.feature_group.to_numpy(dtype=np.uint64)),
    )
    X = raw.drop(columns=["y", "duration"]).copy()
    X["pdays_recorded"] = X.pdays.ne(999).astype(int)
    X["pdays"] = X.pdays.replace(999, np.nan)
    check(
        "raw model schema excludes duration and target",
        "duration" not in X and "y" not in X and (X.shape[1] == 20),
    )
    check(
        "recorded-pdays flag exact semantics",
        np.array_equal(X.pdays_recorded.to_numpy(), raw.pdays.ne(999).astype(int).to_numpy()),
    )
    check(
        "pdays missingness follows sentinel",
        np.array_equal(X.pdays.isna().to_numpy(), raw.pdays.eq(999).to_numpy()),
    )
    check(
        "positive previous count differs from pdays flag",
        int((raw.iloc[test].previous.gt(0) & raw.iloc[test].pdays.eq(999)).sum()) == 2009,
    )
    check(
        "development field discrepancy exposed",
        int((raw.iloc[dev].previous.gt(0) & raw.iloc[dev].pdays.eq(999)).sum()) == 2087,
    )
    check(
        "no-history outcome invariant",
        raw.loc[raw.previous.eq(0), "poutcome"].eq("nonexistent").all(),
    )
    check(
        "recorded pdays requires positive previous count",
        raw.loc[raw.pdays.ne(999), "previous"].gt(0).all(),
    )
    folds = pd.read_csv(R / "fold_summary.csv")
    tuning_union = set()
    stability_appearances = []
    for row in folds.itertuples():
        va = np.arange(row.validation_min, row.validation_max + 1)
        before = dev[dev < row.validation_min - 50]
        tr = before[~np.isin(groups[before], groups[va])]
        check(
            row.fold + " chronology and tuple purge",
            tr.max() + 50 < va.min() and (not set(groups[tr]) & set(groups[va])),
        )
        check(
            row.fold + " counts and prevalence",
            len(tr) == row.train_rows
            and len(va) == row.validation_rows
            and near(y[va].mean(), row.validation_prevalence),
        )
        if row.scheme == "tuning":
            tuning_union.update(va)
        else:
            stability_appearances.extend(va)
    check("stability appearances correctly disclosed", len(stability_appearances) == 23688)
    check(
        "stability unique observations correctly disclosed",
        len(set(stability_appearances)) == 13818,
    )
    check(
        "stability reuse inside tuning union disclosed",
        set(stability_appearances) <= tuning_union
        and load("window_reuse_audit.json")["all_within_tuning_validation"],
    )
    studies = load("all_studies.json")
    trials = load("trials.json")
    check(
        "nine seeded studies",
        len(studies) == 9
        and {(s["family"], s["seed"]) for s in studies}
        == {(f, s) for f in ["RF", "AdaBoost", "HGB"] for s in [17, 43, 91]},
    )
    check(
        "equal full budget", len(trials) == 270 and all((len(s["trials"]) == 30 for s in studies))
    )
    check(
        "three completed folds per trial",
        all((t["state"] == "COMPLETE" and len(t["fold_ap"]) == 3 for t in trials)),
    )
    check("objective arithmetic mean", all((near(t["ap"], np.mean(t["fold_ap"])) for t in trials)))
    for study in studies:
        ref = json.loads(
            (root / "reference" / f"{study['family']}_{study['seed']}.json").read_text()
        )
        compare(
            f"{study['family']} s{study['seed']} all trials reproduced",
            all(
                (
                    a["params"] == b["params"] and near(a["ap"], b["ap"])
                    for a, b in zip(study["trials"], ref["trials"], strict=True)
                )
            ),
        )
        check(
            f"{study['family']} s{study['seed']} best winner correct",
            near(study["best_ap"], max((t["ap"] for t in study["trials"])))
            and study["params"] == study["trials"][study["best_trial"]]["params"],
        )
    check(
        "conditional RF feature fraction",
        all(
            (
                ("feature_fraction" in t["params"]) == (t["params"]["feature_mode"] == "fraction")
                for t in trials
                if t["family"] == "RF"
            )
        ),
    )
    check(
        "conditional HGB positive L2",
        all(
            (
                ("l2_regularization" in t["params"]) == (t["params"]["l2_mode"] == "positive")
                for t in trials
                if t["family"] == "HGB"
            )
        ),
    )
    allc = pd.read_csv(R / "all_configurations.csv").sort_values(
        ["mean_ap", "model"], ascending=[False, True]
    )
    sf = pd.read_csv(R / "stability_folds.csv")
    check(
        "all candidate labels receive six windows",
        len(allc) == 13 and len(sf) == 78 and sf.groupby("model").size().eq(6).all(),
    )
    for row in allc.itertuples():
        part = sf[sf.model == row.model]
        check(
            row.model + " mean and SD",
            near(row.mean_ap, part.ap.mean()) and near(row.sd_ap, part.ap.std()),
        )
    check(
        "frozen choice follows original rule", allc.iloc[0].model == selection["selected"]["label"]
    )
    compare(
        "frozen selection byte identity",
        digest(R / "final_selection.json") == digest(root / "reference/final_selection.json"),
    )
    pp = pd.read_csv(R / "selected_development_predictions.csv")
    aa = pp[pp.fold.str.startswith("A")]
    precision, recall, thresholds = precision_recall_curve(aa.y, aa.probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    chosen = thresholds[np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-14))[-1]]
    check("frozen threshold uses development F1", near(chosen, selection["threshold"]))
    training = pd.read_csv(R / "training_randomness.csv")
    check(
        "training randomness fully crossed",
        len(training) == 120
        and set(training.seed) == set(range(100, 110))
        and training.groupby(["model", "seed"]).size().eq(6).all(),
    )
    pred = pd.read_csv(R / "test_predictions.csv")
    p = pred.probability.to_numpy()
    yy = pred.target.to_numpy()
    expected = pd.read_csv(root / "reference/test_predictions.csv")
    check(
        "test source rows and targets",
        np.array_equal(pred.source_row, test) and np.array_equal(yy, y[test]),
    )
    compare(
        "all original holdout probabilities exactly preserved",
        np.array_equal(p, expected.probability.to_numpy()),
    )
    for name, fn in [
        ("ap", average_precision_score),
        ("auc", roc_auc_score),
        ("brier", brier_score_loss),
        ("logloss", log_loss),
    ]:
        check("final " + name, near(final[name], fn(yy, p)))
    for name, t in [("default_threshold", 0.5), ("development_threshold", selection["threshold"])]:
        cm = confusion_matrix(yy, p >= t, labels=[0, 1]).ravel()
        check(
            name + " confusion counts",
            np.array_equal(cm, [final[name][k] for k in ["tn", "fp", "fn", "tp"]]),
        )
    if check_model:
        model = joblib.load(root / "selected_model.joblib")
        check("serialized model input names", list(model.feature_names_in_) == list(X.columns))
        check(
            "serialized model probabilities",
            np.allclose(model.predict_proba(X.iloc[test])[:, 1], p, rtol=1e-12, atol=1e-14),
        )
    tr = dev[~np.isin(groups[dev], groups[test])]
    check(
        "final training isolation and count",
        len(tr) == 32899 and (not set(groups[tr]) & set(groups[test])),
    )
    ss = pd.read_csv(R / "test_slices.csv").set_index("slice")
    check("literal pdays labels present", {"pdays != 999", "pdays = 999"} <= set(ss.index))
    check(
        "literal previous-count labels present",
        {"previous > 0", "previous = 0", "previous > 0 & pdays = 999"} <= set(ss.index),
    )
    check(
        "ambiguous contact labels removed",
        not {"prior contact", "no prior contact"} & set(ss.index),
    )
    frame = raw.iloc[test].reset_index(drop=True)
    for name, mask, n in [
        ("pdays != 999", frame.pdays.ne(999), 1341),
        ("pdays = 999", frame.pdays.eq(999), 6897),
        ("previous > 0", frame.previous.gt(0), 3350),
        ("previous = 0", frame.previous.eq(0), 4888),
        ("previous > 0 & pdays = 999", frame.previous.gt(0) & frame.pdays.eq(999), 2009),
    ]:
        actual = ss.loc[name]
        m = mask.to_numpy()
        check(
            name + " count and AP",
            int(m.sum()) == n == int(actual.n)
            and near(actual.ap, average_precision_score(yy[m], p[m])),
        )
        check(
            name + " recall semantics",
            near(
                actual.recall,
                ((p[m] >= selection["threshold"]) & yy[m].astype(bool)).sum() / yy[m].sum(),
            ),
        )
    check(
        "history cross-tab accounts for all rows",
        pd.read_csv(R / "history_audit.csv").groupby("partition").n.sum().to_dict()
        == {"development": 32900, "test descriptive": 8238},
    )
    numerical = pd.read_csv(R / "numeric_summary.csv")
    macro = pd.read_csv(R / "macro_shift.csv")
    check(
        "expanded numerical EDA populated",
        len(numerical) == 16 and numerical["maximum"].ge(numerical["minimum"]).all(),
    )
    check(
        "five macro regime comparisons",
        len(macro) == 5 and macro.standardized_mean_shift.notna().all(),
    )
    support = pd.read_csv(R / "fold_feature_support.csv")
    unseen = pd.read_csv(R / "fold_unseen_categories.csv")
    check(
        "empty numeric support audited per window",
        len(support) == 9 and int(support.empty_pdays_training.sum()) == 5,
    )
    check(
        "unseen categorical support audited per window",
        len(unseen) == 90 and unseen.unseen_validation_fraction.between(0, 1).all(),
    )
    check(
        "empty-support and literal pdays counts agree",
        np.array_equal(
            support.empty_pdays_training.to_numpy(), support.train_recorded_pdays.eq(0).to_numpy()
        ),
    )
    diag = pd.read_csv(R / "protocol_sensitivity_folds.csv")
    manifest = pd.read_csv(R / "diagnostic_window_manifest.csv")
    check(
        "diagnostic conditions and reused fits",
        len(diag) == 108 and diag.reference_evaluation_reused.sum() == 18,
    )
    check(
        "diagnostic fits development-only",
        manifest.max_source_row_used.max() < 32900
        and manifest.training_max.lt(manifest.validation_min).all(),
    )
    check("gap sensitivity covers 0 50 200", set(diag[diag.variant == "gap"].gap) == {0, 50, 200})
    check(
        "window sensitivity covers 10 and 14 percent",
        set(diag[diag.variant == "window"].validation_fraction) == {0.1, 0.14},
    )
    check(
        "tuple purge-off sensitivity included",
        (~diag[diag.variant == "purge"].purge).all() and len(diag[diag.variant == "purge"]) == 18,
    )
    contract = load("diagnostic_contract.json")
    check(
        "diagnostic role and frozen outputs explicit",
        contract["post_assessment_diagnostic"]
        and contract["development_only_sensitivity"]
        and (not contract["selected_configuration_changed"])
        and (not contract["threshold_changed"])
        and (not contract["test_predictions_changed"]),
    )
    fit = pd.read_csv(R / "fit_log.csv")
    restored = fit.restored_from_cache.astype(bool)
    check("full computation ledger", len(fit) == 1102 and timing["workflow_fit_records"] == 1102)
    check(
        "executed and restored costs separated",
        timing["executed_fits"] == int((~restored).sum())
        and timing["restored_search_fit_records"] == int(restored.sum())
        and (timing["executed_fits"] + timing["restored_search_fit_records"] == 1102),
    )
    check(
        "one final refit and 90 added diagnostic fits",
        fit.phase.eq("final_refit").sum() == 1 and fit.phase.eq("protocol_diagnostics").sum() == 90,
    )
    for length in [50, 100, 250]:
        a = np.load(R / f"bootstrap_block_{length}.npy")
        b = np.load(root / "reference" / f"bootstrap_block_{length}.npy")
        row = pd.read_csv(R / "bootstrap_intervals.csv").set_index("block_rows").loc[length]
        if a.shape != (2000, 2):
            raise AssertionError(f"Invalid block{length} bootstrap shape: {a.shape}")
        compare(f"block{length} frozen draws", np.array_equal(a, b))
        check(
            f"block{length} AP quantiles",
            near(np.quantile(a[:, 0], 0.025), row.ap_low)
            and near(np.quantile(a[:, 0], 0.975), row.ap_high),
        )
    result = {
        "passed": True,
        "count": len(checks),
        "checks": checks,
        "strict_reference": strict_reference,
        "reference_comparisons": comparisons,
    }
    if save:
        (R / "validation.json").write_text(json.dumps(result, indent=2))
    return result
