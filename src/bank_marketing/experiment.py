"""State-isolated experiment runner for the recorded temporal benchmark.

Every Experiment instance owns its output paths, fit ledger and synchronization
lock. Data and recorded search references are copied into an explicit run folder.
"""

import json
import os
import platform
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import scipy
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .constants import FAMILIES, GAP, MODEL_SEED, N_TRIALS, SAMPLER_SEEDS
from .data import forward_windows, load_dataset, make_preprocessor, variant_windows
from .io import digest, plain, save_json
from .metrics import capacity_metrics, decision_metrics, metrics, slices
from .models import REFERENCES, config_key, make_model, sample_params


class Experiment:
    """Own all mutable state for a single reproducible experiment run."""

    def __init__(
        self,
        project_dir: Path,
        output_dir: Path,
        *,
        fresh_search: bool = False,
        strict_reference: bool = False,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.root = Path(output_dir).resolve()
        if self.root == self.project_dir:
            raise ValueError("Choose a dedicated output directory, such as outputs/reproduction.")
        self.strict_reference = strict_reference
        self.fresh_search = fresh_search
        self.results_dir = self.root / "results"
        self.fit_log = []
        self.log_lock = threading.Lock()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "studies").mkdir(exist_ok=True)
        (self.root / "data").mkdir(exist_ok=True)
        (self.root / "reference").mkdir(exist_ok=True)
        for name in ["bank-additional-full.csv", "bank-additional-names.txt"]:
            source = self.project_dir / "data" / name
            if not source.is_file():
                raise FileNotFoundError(
                    f"Source data missing: {source}. Clone the complete repository."
                )
            shutil.copyfile(source, self.root / "data" / name)
        for source in (self.project_dir / "reference").iterdir():
            if source.is_file():
                shutil.copyfile(source, self.root / "reference" / source.name)
        if not self.fresh_search:
            for family in FAMILIES:
                for seed in SAMPLER_SEEDS:
                    name = f"{family}_{seed}.json"
                    shutil.copyfile(
                        self.root / "reference" / name, self.results_dir / "studies" / name
                    )
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def load_data(self):
        """Load verified run-local data and fixed development/test partitions."""
        return load_dataset(self.root / "data" / "bank-additional-full.csv")

    def prepare(self):
        raw, X, y, groups, dev, test = self.load_data()
        tuning = forward_windows(dev, groups, "tuning")
        stability = forward_windows(dev, groups, "A") + forward_windows(dev, groups, "B")
        protocol = dict(
            task="pre-call subscription ranking",
            primary_metric="mean window average precision",
            n_trials=N_TRIALS,
            sampler_seeds=SAMPLER_SEEDS,
            model_seed=MODEL_SEED,
            gap_rows=GAP,
            startup_completed=10,
            adaptive_trials=20,
            n_ei_candidates=24,
            multivariate=False,
            families=FAMILIES,
            test_boundary=int(0.8 * len(raw)),
            development_rows=len(dev),
            selection="maximum six-window mean AP; exact ties ascending label",
            threshold="maximum pooled forward scheme-A F1; ties highest threshold",
            final_assessment="one selected configuration; moving-block bootstrap conditional on fitted model",
            source_sha256=digest(self.root / "data" / "bank-additional-full.csv"),
        )
        save_json(self.results_dir / "protocol.json", protocol)
        audit = dict(
            total_rows=len(raw),
            original_features=20,
            model_input_columns=len(X.columns),
            numeric_columns=list(X.select_dtypes(exclude="object").columns),
            categorical_columns=list(X.select_dtypes("object").columns),
            development_rows=len(dev),
            test_rows=len(test),
            gap_rows=GAP,
            development_positives=int(y[dev].sum()),
            development_prevalence=float(y[dev].mean()),
            development_feature_groups=int(np.unique(groups[dev]).size),
            development_extra_duplicate_rows=int(len(dev) - np.unique(groups[dev]).size),
            development_unknown_counts={
                c: int((X.iloc[dev][c] == "unknown").sum()) for c in X.select_dtypes("object")
            },
            development_sentinel_999=int(raw.iloc[dev].pdays.eq(999).sum()),
            raw_missing=int(raw.iloc[dev].isna().sum().sum()),
        )
        save_json(self.results_dir / "eda.json", audit)
        manifest = []
        for scheme, folds in [("tuning", tuning), ("stability", stability)]:
            for label, tr, va, purged in folds:
                manifest.append(
                    dict(
                        scheme=scheme,
                        fold=label,
                        train_rows=len(tr),
                        validation_rows=len(va),
                        train_max=int(tr.max()),
                        validation_min=int(va.min()),
                        validation_max=int(va.max()),
                        purged_training_rows=purged,
                        train_prevalence=float(y[tr].mean()),
                        validation_prevalence=float(y[va].mean()),
                    )
                )
        pd.DataFrame(manifest).to_csv(self.results_dir / "fold_summary.csv", index=False)
        split = np.full(len(raw), "boundary_gap", dtype=object)
        split[dev] = "development"
        split[test] = "test"
        pd.DataFrame(
            {"source_row": np.arange(len(raw)), "partition": split, "feature_group": groups}
        ).to_csv(self.results_dir / "split_manifest.csv", index=False)
        print(
            "Prepared fixed protocol:",
            len(dev),
            "development rows;",
            len(test),
            "protected test rows.",
            flush=True,
        )
        return (raw, X, y, groups, dev, test, tuning, stability)

    def fit_predict(self, X, y, tr, va, family, params, seed, phase, label, fold):
        started = time.perf_counter()
        pipe = Pipeline(
            [("preprocess", make_preprocessor(X)), ("model", make_model(family, params, seed))]
        )
        pipe.fit(X.iloc[tr], y[tr])
        train_p = pipe.predict_proba(X.iloc[tr])[:, 1]
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        elapsed = time.perf_counter() - started
        record = dict(
            phase=phase,
            model=label,
            fold=fold,
            seed=seed,
            train_rows=len(tr),
            validation_rows=len(va),
            seconds=elapsed,
            restored_from_cache=False,
            train_ap=float(average_precision_score(y[tr], train_p)),
            **metrics(y[va], p),
        )
        with self.log_lock:
            self.fit_log.append(record)
        return (pipe, p, record)

    def run_family(self, family, X, y, tuning):
        outputs = []
        for seed in SAMPLER_SEEDS:
            out = self.results_dir / "studies" / f"{family}_{seed}.json"
            if out.exists() and (not self.fresh_search):
                obj = json.loads(out.read_text())
                outputs.append(obj)
                with self.log_lock:
                    self.fit_log.extend(({**r, "restored_from_cache": True} for r in obj["fits"]))
                print("Restored completed study", family, seed, flush=True)
                continue
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(
                    seed=seed, n_startup_trials=10, n_ei_candidates=24, multivariate=False
                ),
                pruner=optuna.pruners.NopPruner(),
            )
            study.enqueue_trial(REFERENCES[family])
            records = []
            study_fits = []
            started = time.perf_counter()

            def objective(trial):
                p = sample_params(trial, family)
                scores = []
                times = []
                for fold, tr, va, _ in tuning:
                    _, _, record = self.fit_predict(
                        X,
                        y,
                        tr,
                        va,
                        family,
                        p,
                        MODEL_SEED,
                        "tuning",
                        f"{family} s{seed} t{trial.number}",
                        fold,
                    )
                    study_fits.append(record)
                    scores.append(record["ap"])
                    times.append(record["seconds"])
                value = float(np.mean(scores))
                records.append(
                    dict(
                        family=family,
                        sampler_seed=seed,
                        trial=trial.number,
                        params=p,
                        ap=value,
                        fold_ap=scores,
                        fit_seconds=float(sum(times)),
                        state="COMPLETE",
                    )
                )
                if (trial.number + 1) % 10 == 0:
                    print(
                        f"{family} seed {seed}: {trial.number + 1}/{N_TRIALS}; best AP {max((r['ap'] for r in records)):.4f}",
                        flush=True,
                    )
                return value

            study.optimize(objective, n_trials=N_TRIALS)
            best = records[study.best_trial.number]
            obj = dict(
                family=family,
                seed=seed,
                best_trial=study.best_trial.number,
                best_ap=study.best_value,
                params=best["params"],
                trials=records,
                fits=study_fits,
                wall_seconds=time.perf_counter() - started,
            )
            save_json(out, obj)
            outputs.append(obj)
        return outputs

    def search(self, X, y, tuning):
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(self.run_family, family, X, y, tuning) for family in FAMILIES]
            studies = [obj for job in jobs for obj in job.result()]
        save_json(self.results_dir / "all_studies.json", studies)
        trials = [t for study in studies for t in study["trials"]]
        save_json(self.results_dir / "trials.json", trials)
        pd.DataFrame(
            [
                {**t, "params": json.dumps(t["params"]), "fold_ap": json.dumps(t["fold_ap"])}
                for t in trials
            ]
        ).to_csv(self.results_dir / "trials.csv", index=False)
        configs = [dict(label="Tree baseline", family="Tree", params={})]
        configs.extend(
            (dict(label=f"{f} reference", family=f, params=REFERENCES[f]) for f in FAMILIES)
        )
        configs.extend(
            (
                dict(
                    label=f"{s['family']} tuned s{s['seed']}",
                    family=s["family"],
                    params=s["params"],
                )
                for s in studies
            )
        )
        save_json(self.results_dir / "configurations.json", configs)
        return (studies, configs)

    def stability_evaluation(self, X, y, folds, configs):
        summaries = []
        fold_records = []
        predictions = {}
        cache = {}
        for config in configs:
            label = config["label"]
            key = config_key(config)
            if key not in cache:
                records = []
                preds = []
                for fold, tr, va, _ in folds:
                    _, p, record = self.fit_predict(
                        X,
                        y,
                        tr,
                        va,
                        config["family"],
                        config["params"],
                        MODEL_SEED,
                        "stability",
                        label,
                        fold,
                    )
                    records.append(record)
                    preds.append(
                        pd.DataFrame({"fold": fold, "source_row": va, "y": y[va], "probability": p})
                    )
                cache[key] = (records, pd.concat(preds, ignore_index=True))
            records, preds = cache[key]
            for record in records:
                fold_records.append({**record, "model": label})
            predictions[label] = preds
            row = dict(
                model=label,
                family=config["family"],
                params=json.dumps(config["params"]),
                mean_ap=float(np.mean([r["ap"] for r in records])),
                sd_ap=float(np.std([r["ap"] for r in records], ddof=1)),
                mean_train_ap=float(np.mean([r["train_ap"] for r in records])),
                mean_auc=float(np.mean([r["auc"] for r in records])),
                mean_brier=float(np.mean([r["brier"] for r in records])),
                mean_logloss=float(np.mean([r["logloss"] for r in records])),
            )
            summaries.append(row)
            print("Stability", label, f"AP {row['mean_ap']:.4f}", flush=True)
        table = (
            pd.DataFrame(summaries)
            .sort_values(["mean_ap", "model"], ascending=[False, True])
            .reset_index(drop=True)
        )
        table.to_csv(self.results_dir / "all_configurations.csv", index=False)
        pd.DataFrame(fold_records).to_csv(self.results_dir / "stability_folds.csv", index=False)
        reps = {
            f: table[(table.family == f) & table.model.str.contains("tuned")].iloc[0].model
            for f in FAMILIES
        }
        main_labels = (
            ["Tree baseline"] + [f"{f} reference" for f in FAMILIES] + [reps[f] for f in FAMILIES]
        )
        table.set_index("model").loc[main_labels].reset_index().to_csv(
            self.results_dir / "comparison.csv", index=False
        )
        save_json(self.results_dir / "representatives.json", reps)
        selected = next((c for c in configs if c["label"] == table.iloc[0].model))
        runner = next(
            (
                c
                for name in table.model
                for c in configs
                if c["label"] == name and config_key(c) != config_key(selected)
            )
        )
        chosen = predictions[selected["label"]]
        chosen.to_csv(self.results_dir / "selected_development_predictions.csv", index=False)
        one_scheme = chosen[chosen.fold.str.startswith("A")]
        precision, recall, thresholds = precision_recall_curve(one_scheme.y, one_scheme.probability)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
        maximum = float(f1.max())
        threshold = float(
            thresholds[np.flatnonzero(np.isclose(f1, maximum, rtol=0, atol=1e-14))[-1]]
        )
        selection = dict(
            selected=selected,
            runner_up=runner,
            mean_ap=float(table.iloc[0].mean_ap),
            sd_ap=float(table.iloc[0].sd_ap),
            threshold=threshold,
            threshold_development_f1=maximum,
            threshold_rows=len(one_scheme),
            threshold_source="selected forward scheme A",
            unique_configurations=len(cache),
            selection_completed_before_test=True,
        )
        save_json(self.results_dir / "final_selection.json", selection)
        return (table, selection, predictions)

    def training_randomness(self, X, y, folds, selection):
        records = []
        for config in [selection["selected"], selection["runner_up"]]:
            for seed in range(100, 110):
                for fold, tr, va, _ in folds:
                    _, _, record = self.fit_predict(
                        X,
                        y,
                        tr,
                        va,
                        config["family"],
                        config["params"],
                        seed,
                        "training_randomness",
                        config["label"],
                        fold,
                    )
                    records.append(record)
            print("Training-seed cross complete:", config["label"], flush=True)
        df = pd.DataFrame(records)
        df.to_csv(self.results_dir / "training_randomness.csv", index=False)
        summary = df.groupby(["model", "seed"]).agg(mean_ap=("ap", "mean")).reset_index()
        summary.to_csv(self.results_dir / "training_seed_means.csv", index=False)
        a = df[df.model == selection["selected"]["label"]].set_index(["seed", "fold"]).ap
        b = df[df.model == selection["runner_up"]["label"]].set_index(["seed", "fold"]).ap
        delta = a - b
        save_json(
            self.results_dir / "training_randomness_summary.json",
            dict(
                mean_matched_delta=float(delta.mean()),
                sd_matched_delta=float(delta.std()),
                selected_wins=int((delta > 0).sum()),
                ties=int((delta == 0).sum()),
                pairs=len(delta),
                seed_summary=summary.to_dict("records"),
            ),
        )

    def development_diagnostics(self, X, y, folds, selection, predictions):
        config = selection["selected"]
        importance = []
        for fold, tr, va, _ in folds[:3]:
            pipe, _, _ = self.fit_predict(
                X,
                y,
                tr,
                va,
                config["family"],
                config["params"],
                MODEL_SEED,
                "importance",
                config["label"],
                fold,
            )
            perm = permutation_importance(
                pipe,
                X.iloc[va],
                y[va],
                scoring="average_precision",
                n_repeats=5,
                random_state=901,
                n_jobs=1,
            )
            for i, c in enumerate(X.columns):
                for repeat, value in enumerate(perm.importances[i]):
                    importance.append(
                        dict(fold=fold, feature=c, repeat=repeat, ap_drop=float(value))
                    )
        pd.DataFrame(importance).to_csv(
            self.results_dir / "permutation_importance_raw.csv", index=False
        )
        pd.DataFrame(importance).groupby("feature").ap_drop.agg(["mean", "std"]).sort_values(
            "mean", ascending=False
        ).reset_index().to_csv(self.results_dir / "permutation_importance.csv", index=False)
        pred = predictions[config["label"]]
        pred = pred[pred.fold.str.startswith("A")]
        slices(
            X,
            pred.y.to_numpy(),
            pred.probability.to_numpy(),
            pred.source_row.to_numpy(),
            selection["threshold"],
        ).to_csv(self.results_dir / "development_slices.csv", index=False)

    def block_bootstrap(self, y, p):
        output = []
        n = len(y)
        for length in [50, 100, 250]:
            rng = np.random.default_rng(9000 + length)
            values = []
            for _ in range(2000):
                starts = rng.integers(0, n, size=int(np.ceil(n / length)))
                idx = ((starts[:, None] + np.arange(length)) % n).ravel()[:n]
                values.append(
                    [average_precision_score(y[idx], p[idx]), roc_auc_score(y[idx], p[idx])]
                )
            a = np.asarray(values)
            np.save(self.results_dir / f"bootstrap_block_{length}.npy", a)
            output.append(
                dict(
                    block_rows=length,
                    draws=2000,
                    ap_low=float(np.quantile(a[:, 0], 0.025)),
                    ap_high=float(np.quantile(a[:, 0], 0.975)),
                    auc_low=float(np.quantile(a[:, 1], 0.025)),
                    auc_high=float(np.quantile(a[:, 1], 0.975)),
                )
            )
        pd.DataFrame(output).to_csv(self.results_dir / "bootstrap_intervals.csv", index=False)
        return output

    def final_assessment(self, raw, X, y, groups, dev, test, selection):
        selection_hash = digest(self.results_dir / "final_selection.json")
        tr = dev[~np.isin(groups[dev], groups[test])]
        config = selection["selected"]
        pipe, p, record = self.fit_predict(
            X,
            y,
            tr,
            test,
            config["family"],
            config["params"],
            MODEL_SEED,
            "final_refit",
            config["label"],
            "test",
        )
        assert selection_hash == digest(self.results_dir / "final_selection.json")
        threshold = selection["threshold"]
        out = dict(
            model=config["label"],
            training_rows=len(tr),
            purged_rows=len(dev) - len(tr),
            test_rows=len(test),
            test_positives=int(y[test].sum()),
            **metrics(y[test], p),
            default_threshold=decision_metrics(y[test], p, 0.5),
            development_threshold=decision_metrics(y[test], p, threshold),
            top20=capacity_metrics(y[test], p),
            selection_sha256_before_test=selection_hash,
            mean_probability=float(p.mean()),
            observed_prevalence=float(y[test].mean()),
        )
        prior = np.full(len(test), y[tr].mean())
        out["training_prior_reference"] = metrics(y[test], prior)
        out["test_prevalence_reference_brier"] = float(y[test].mean() * (1 - y[test].mean()))
        save_json(self.results_dir / "final_test_metrics.json", out)
        pred = pd.DataFrame(
            {"source_row": test, "feature_group": groups[test], "target": y[test], "probability": p}
        )
        pred["prediction_default"] = (p >= 0.5).astype(int)
        pred["prediction_development_threshold"] = (p >= threshold).astype(int)
        pred["absolute_probability_error"] = abs(p - y[test])
        pred.to_csv(self.results_dir / "test_predictions.csv", index=False)
        pred.sort_values(
            ["absolute_probability_error", "source_row"], ascending=[False, True]
        ).head(12).to_csv(self.results_dir / "largest_test_errors.csv", index=False)
        slices(X, y[test], p, test, threshold).to_csv(
            self.results_dir / "test_slices.csv", index=False
        )
        temporal = []
        for k, ii in enumerate(np.array_split(np.arange(len(test)), 5)):
            temporal.append(
                dict(
                    block=k + 1,
                    n=len(ii),
                    **metrics(y[test][ii], p[ii]),
                    mean_probability=float(p[ii].mean()),
                )
            )
        pd.DataFrame(temporal).to_csv(self.results_dir / "test_temporal_blocks.csv", index=False)
        calibration = []
        bins = np.minimum((p * 10).astype(int), 9)
        for b in range(10):
            mask = bins == b
            if mask.any():
                calibration.append(
                    dict(
                        bin=b,
                        n=int(mask.sum()),
                        mean_probability=float(p[mask].mean()),
                        observed_rate=float(y[test][mask].mean()),
                    )
                )
        pd.DataFrame(calibration).to_csv(self.results_dir / "test_calibration.csv", index=False)
        out["bootstrap"] = self.block_bootstrap(y[test], p)
        save_json(self.results_dir / "final_test_metrics.json", out)
        import joblib

        joblib.dump(pipe, self.root / "selected_model.joblib", compress=3)
        print(
            "Frozen holdout assessment:",
            json.dumps({k: out[k] for k in ["model", "ap", "auc", "brier", "logloss"]}, indent=2),
            flush=True,
        )
        return out

    def run(self):
        """Recompute the fixed-protocol experiment and return development and holdout results."""
        self.fit_log.clear()
        started = time.perf_counter()
        threadpool_limits(limits=1)
        raw, X, y, groups, dev, test, tuning, folds = self.prepare()
        studies, configs = self.search(X, y, tuning)
        self.assert_study_reproduction(studies)
        table, selection, predictions = self.stability_evaluation(X, y, folds, configs)
        self.assert_frozen_selection(selection)
        self.training_randomness(X, y, folds, selection)
        self.development_diagnostics(X, y, folds, selection, predictions)
        final = self.final_assessment(raw, X, y, groups, dev, test, selection)
        self.assert_reference_predictions()
        self.extended_diagnostics(raw, X, y, groups, dev, test, folds, selection)
        logs = pd.DataFrame(self.fit_log)
        logs.to_csv(self.results_dir / "fit_log.csv", index=False)
        restored = logs.restored_from_cache.astype(bool)
        timing = dict(
            wall_seconds=time.perf_counter() - started,
            workflow_fit_records=len(logs),
            executed_fits=int((~restored).sum()),
            restored_search_fit_records=int(restored.sum()),
            executed_fit_predict_seconds=float(logs.loc[~restored, "seconds"].sum()),
            recorded_fit_predict_seconds=float(logs.seconds.sum()),
            fits_by_phase=logs.phase.value_counts().to_dict(),
            family_concurrency=3,
            estimator_threads=1,
            study_wall_seconds={f"{s['family']}_{s['seed']}": s["wall_seconds"] for s in studies},
        )
        save_json(self.results_dir / "timing.json", plain(timing))
        save_json(
            self.results_dir / "environment.json",
            dict(
                python=sys.version,
                platform=platform.platform(),
                machine=platform.machine(),
                cpu_count=os.cpu_count(),
                numpy=np.__version__,
                pandas=pd.__version__,
                scipy=scipy.__version__,
                sklearn=sklearn.__version__,
                optuna=optuna.__version__,
            ),
        )
        print(table[["model", "mean_ap", "sd_ap", "mean_train_ap"]].to_string(index=False))
        print(
            "Fits executed in this run:",
            timing["executed_fits"],
            "| restored search-fit records:",
            timing["restored_search_fit_records"],
            "| elapsed seconds:",
            timing["wall_seconds"],
            flush=True,
        )
        return dict(comparison=table, selection=selection, final=final)

    def assert_frozen_selection(self, selection):
        """Report development selection agreement; optionally require exact replication."""
        expected = json.loads((self.root / "reference/final_selection.json").read_text())
        comparison = dict(
            selected_configuration_matches=selection["selected"] == expected["selected"],
            threshold_matches=bool(
                np.isclose(selection["threshold"], expected["threshold"], rtol=1e-12, atol=1e-14)
            ),
            threshold_delta=float(selection["threshold"] - expected["threshold"]),
            strict_reference=self.strict_reference,
        )
        save_json(self.results_dir / "selection_reference_comparison.json", comparison)
        if self.strict_reference:
            assert selection == expected, (
                "Strict reference selection differs; review platform and numerical environment."
            )

    def assert_study_reproduction(self, studies):
        """Compare the recorded search path and expose platform-dependent fresh-search changes."""
        comparisons = []
        for study in studies:
            expected = json.loads(
                (self.root / "reference" / f"{study['family']}_{study['seed']}.json").read_text()
            )
            pairs = list(zip(study["trials"], expected["trials"], strict=True))
            parameters_match = all(a["params"] == b["params"] for a, b in pairs)
            scores_match = all(
                np.isclose(a["ap"], b["ap"], rtol=1e-12, atol=1e-14)
                and np.allclose(a["fold_ap"], b["fold_ap"], rtol=1e-12, atol=1e-14)
                for a, b in pairs
            )
            winner_matches = (
                study["params"] == expected["params"]
                and study["best_trial"] == expected["best_trial"]
            )
            comparisons.append(
                dict(
                    family=study["family"],
                    seed=study["seed"],
                    parameters_match=parameters_match,
                    scores_match=bool(scores_match),
                    winner_matches=winner_matches,
                )
            )
            if self.strict_reference:
                assert parameters_match and scores_match and winner_matches, (
                    "Strict search reference differs; review platform and numerical environment."
                )
        save_json(self.results_dir / "search_reference_comparison.json", comparisons)
        print(
            "Compared all search trials with the recorded reference; strict mode:",
            self.strict_reference,
            flush=True,
        )

    def assert_reference_predictions(self):
        """Check row identity and report score differences against the reference environment."""
        expected = pd.read_csv(self.root / "reference/test_predictions.csv")
        actual = pd.read_csv(self.results_dir / "test_predictions.csv")
        assert np.array_equal(actual.source_row.to_numpy(), expected.source_row.to_numpy())
        assert np.array_equal(actual.target.to_numpy(), expected.target.to_numpy())
        delta = np.abs(actual.probability.to_numpy() - expected.probability.to_numpy())
        exact = bool(np.array_equal(actual.probability.to_numpy(), expected.probability.to_numpy()))
        block_matches = {
            str(length): bool(
                np.array_equal(
                    np.load(self.results_dir / f"bootstrap_block_{length}.npy"),
                    np.load(self.root / "reference" / f"bootstrap_block_{length}.npy"),
                )
            )
            for length in [50, 100, 250]
        }
        save_json(
            self.results_dir / "prediction_reference_comparison.json",
            dict(
                probabilities_exact=exact,
                max_absolute_score_delta=float(delta.max()),
                mean_absolute_score_delta=float(delta.mean()),
                bootstrap_arrays_exact=block_matches,
                strict_reference=self.strict_reference,
            ),
        )
        if self.strict_reference:
            assert exact, (
                "Strict reference probabilities differ; review platform and numerical environment."
            )
            assert all(block_matches.values()), "Strict reference bootstrap draws differ."
        print("Reference score comparison saved; exact agreement:", exact, flush=True)

    def history_audit(self, raw, dev, test):
        rows = []
        cross = []
        numeric = []
        macro = []
        numeric_features = [
            "age",
            "campaign",
            "previous",
            "pdays",
            "euribor3m",
            "emp.var.rate",
            "cons.conf.idx",
            "nr.employed",
        ]
        macro_features = [
            "emp.var.rate",
            "cons.price.idx",
            "cons.conf.idx",
            "euribor3m",
            "nr.employed",
        ]
        for partition, idx in [("development", dev), ("test descriptive", test)]:
            frame = raw.iloc[idx]
            for recorded in [False, True]:
                for previous in [False, True]:
                    m = frame.pdays.ne(999).eq(recorded) & frame.previous.gt(0).eq(previous)
                    rows.append(
                        dict(
                            partition=partition,
                            pdays_condition="pdays != 999" if recorded else "pdays = 999",
                            previous_condition="previous > 0" if previous else "previous = 0",
                            n=int(m.sum()),
                        )
                    )
            c = frame.assign(
                pdays_condition=np.where(frame.pdays.ne(999), "pdays != 999", "pdays = 999"),
                previous_condition=np.where(frame.previous.gt(0), "previous > 0", "previous = 0"),
            )
            part = (
                c.groupby(["previous_condition", "pdays_condition", "poutcome"], observed=True)
                .size()
                .reset_index(name="n")
            )
            part["partition"] = partition
            cross.extend(part.to_dict("records"))
            for feature in numeric_features:
                v = frame[feature].replace(999, np.nan) if feature == "pdays" else frame[feature]
                numeric.append(
                    dict(
                        partition=partition,
                        feature=feature,
                        n=int(v.notna().sum()),
                        missing=int(v.isna().sum()),
                        mean=float(v.mean()),
                        sd=float(v.std()),
                        minimum=float(v.min()),
                        p05=float(v.quantile(0.05)),
                        p25=float(v.quantile(0.25)),
                        median=float(v.median()),
                        p75=float(v.quantile(0.75)),
                        p95=float(v.quantile(0.95)),
                        maximum=float(v.max()),
                    )
                )
        for feature in macro_features:
            a = raw.iloc[dev][feature]
            b = raw.iloc[test][feature]
            macro.append(
                dict(
                    feature=feature,
                    dev_min=float(a.min()),
                    dev_max=float(a.max()),
                    dev_mean=float(a.mean()),
                    test_min=float(b.min()),
                    test_max=float(b.max()),
                    test_mean=float(b.mean()),
                    standardized_mean_shift=float((b.mean() - a.mean()) / a.std()),
                    test_fraction_outside_development_range=float(
                        ((b < a.min()) | (b > a.max())).mean()
                    ),
                )
            )
        pd.DataFrame(rows).to_csv(self.results_dir / "history_audit.csv", index=False)
        pd.DataFrame(cross).to_csv(self.results_dir / "history_poutcome.csv", index=False)
        pd.DataFrame(numeric).to_csv(self.results_dir / "numeric_summary.csv", index=False)
        pd.DataFrame(macro).to_csv(self.results_dir / "macro_shift.csv", index=False)
        assert (raw.previous >= 0).all() and (raw.pdays >= 0).all()
        assert raw.loc[raw.previous.eq(0), "poutcome"].eq("nonexistent").all()
        assert raw.loc[raw.pdays.ne(999), "previous"].gt(0).all()
        return dict(
            development_discrepant=int(
                (raw.iloc[dev].previous.gt(0) & raw.iloc[dev].pdays.eq(999)).sum()
            ),
            test_discrepant=int(
                (raw.iloc[test].previous.gt(0) & raw.iloc[test].pdays.eq(999)).sum()
            ),
            interpretation="pdays != 999 is a recorded-interval indicator; previous > 0 is a separate history-count condition",
            mechanism="unresolved in the released metadata; no substantive mechanism inferred",
        )

    def feature_support_audit(self, raw, X, dev, groups, tuning, stability):
        support = []
        categories = []
        for fold, tr, va, _ in tuning + stability:
            a = raw.iloc[tr]
            b = raw.iloc[va]
            row = dict(
                fold=fold,
                train_rows=len(tr),
                validation_rows=len(va),
                train_positive_previous=int(a.previous.gt(0).sum()),
                validation_positive_previous=int(b.previous.gt(0).sum()),
                train_recorded_pdays=int(a.pdays.ne(999).sum()),
                validation_recorded_pdays=int(b.pdays.ne(999).sum()),
                empty_pdays_training=bool(a.pdays.eq(999).all()),
            )
            for feature in X.select_dtypes("object").columns:
                unseen = ~b[feature].isin(a[feature])
                fraction = float(unseen.mean())
                categories.append(
                    dict(
                        fold=fold,
                        feature=feature,
                        training_levels=int(a[feature].nunique()),
                        unseen_validation_rows=int(unseen.sum()),
                        unseen_validation_fraction=fraction,
                    )
                )
                if feature == "month":
                    row["unseen_month_fraction"] = fraction
                if feature == "poutcome":
                    row["unseen_poutcome_fraction"] = fraction
            support.append(row)
        pd.DataFrame(support).to_csv(self.results_dir / "fold_feature_support.csv", index=False)
        pd.DataFrame(categories).to_csv(
            self.results_dir / "fold_unseen_categories.csv", index=False
        )
        unknown = []
        for partition, idx in [
            ("development", dev),
            ("test descriptive", np.arange(32950, len(raw))),
        ]:
            for feature in X.select_dtypes("object").columns:
                frame = raw.iloc[idx]
                unknown.append(
                    dict(
                        partition=partition,
                        feature=feature,
                        n=len(frame),
                        unknown_rows=int(frame[feature].eq("unknown").sum()),
                        unknown_fraction=float(frame[feature].eq("unknown").mean()),
                    )
                )
        pd.DataFrame(unknown).to_csv(self.results_dir / "unknown_categories.csv", index=False)

    def protocol_sensitivity(self, X, y, groups, dev, selection):
        configurations = json.loads((self.results_dir / "configurations.json").read_text())
        labels = ["RF reference", selection["selected"]["label"], selection["runner_up"]["label"]]
        configs = [next((c for c in configurations if c["label"] == label)) for label in labels]
        existing = pd.read_csv(self.results_dir / "stability_folds.csv")
        rows = []
        window_rows = []
        variants = [
            ("gap", 0, 0.12, True),
            ("gap", 50, 0.12, True),
            ("gap", 200, 0.12, True),
            ("window", 50, 0.1, True),
            ("window", 50, 0.14, True),
            ("purge", 50, 0.12, False),
        ]
        for kind, gap, fraction, purge in variants:
            for config in configs:
                for fold, tr, va, n_purged in variant_windows(dev, groups, fraction, gap, purge):
                    if gap == 50 and fraction == 0.12 and purge:
                        record = (
                            existing[(existing.model == config["label"]) & (existing.fold == fold)]
                            .iloc[0]
                            .to_dict()
                        )
                        reused = True
                    else:
                        _, _, record = self.fit_predict(
                            X,
                            y,
                            tr,
                            va,
                            config["family"],
                            config["params"],
                            MODEL_SEED,
                            "protocol_diagnostics",
                            config["label"],
                            f"{kind}:g{gap}:w{fraction}:p{purge}:{fold}",
                        )
                        reused = False
                    rows.append(
                        dict(
                            variant=kind,
                            gap=gap,
                            validation_fraction=fraction,
                            purge=purge,
                            model=config["label"],
                            fold=fold,
                            ap=float(record["ap"]),
                            auc=float(record["auc"]),
                            prevalence=float(y[va].mean()),
                            train_rows=len(tr),
                            validation_rows=len(va),
                            purged_rows=n_purged,
                            reference_evaluation_reused=reused,
                        )
                    )
                    window_rows.append(
                        dict(
                            variant=kind,
                            gap=gap,
                            validation_fraction=fraction,
                            purge=purge,
                            fold=fold,
                            training_max=int(tr.max()),
                            validation_min=int(va.min()),
                            validation_max=int(va.max()),
                            max_source_row_used=int(max(tr.max(), va.max())),
                        )
                    )
            print(
                "Development protocol diagnostic complete:",
                kind,
                "gap",
                gap,
                "window",
                fraction,
                "purge",
                purge,
                flush=True,
            )
        details = pd.DataFrame(rows)
        details.to_csv(self.results_dir / "protocol_sensitivity_folds.csv", index=False)
        summary = (
            details.groupby(["variant", "gap", "validation_fraction", "purge", "model"], sort=False)
            .agg(
                mean_ap=("ap", "mean"),
                sd_ap=("ap", "std"),
                mean_auc=("auc", "mean"),
                mean_prevalence=("prevalence", "mean"),
                windows=("fold", "size"),
            )
            .reset_index()
        )
        summary.to_csv(self.results_dir / "protocol_sensitivity.csv", index=False)
        pd.DataFrame(window_rows).drop_duplicates().to_csv(
            self.results_dir / "diagnostic_window_manifest.csv", index=False
        )
        assert details.reference_evaluation_reused.sum() == 18
        assert len(details) == 108 and (~details.reference_evaluation_reused).sum() == 90
        return summary

    def extended_diagnostics(self, raw, X, y, groups, dev, test, folds, selection):
        selection_hash = digest(self.results_dir / "final_selection.json")
        prediction_hash = digest(self.results_dir / "test_predictions.csv")
        history = self.history_audit(raw, dev, test)
        self.protocol_sensitivity(X, y, groups, dev, selection)
        tuning = forward_windows(dev, groups, "tuning")
        self.feature_support_audit(raw, X, dev, groups, tuning, folds)
        tuning_rows = set((int(i) for _, _, va, _ in tuning for i in va))
        stability_rows = [int(i) for _, _, va, _ in folds for i in va]
        audit = dict(
            total_validation_appearances=len(stability_rows),
            unique_validation_rows=len(set(stability_rows)),
            all_within_tuning_validation=set(stability_rows) <= tuning_rows,
            reused_validation_appearances=len(stability_rows) - len(set(stability_rows)),
            interpretation="descriptive boundary/history sensitivity with adaptive development reuse",
        )
        save_json(self.results_dir / "window_reuse_audit.json", audit)
        dependence = []
        macro_cols = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
        macro_hash = pd.util.hash_pandas_object(raw.iloc[dev][macro_cols], index=False).to_numpy()
        yy = y[dev]
        for lag in [1, 10, 50, 200]:
            dependence.append(
                dict(
                    lag_contacts=lag,
                    target_autocorrelation=float(np.corrcoef(yy[lag:], yy[:-lag])[0, 1]),
                    same_macro_tuple_fraction=float((macro_hash[lag:] == macro_hash[:-lag]).mean()),
                )
            )
        pd.DataFrame(dependence).to_csv(
            self.results_dir / "development_dependence.csv", index=False
        )
        assert (
            digest(self.results_dir / "final_selection.json") == selection_hash
            and digest(self.results_dir / "test_predictions.csv") == prediction_hash
        )
        save_json(
            self.results_dir / "diagnostic_contract.json",
            dict(
                history=history,
                window_reuse=audit,
                development_only_sensitivity=True,
                selected_configuration_changed=False,
                threshold_changed=False,
                test_predictions_changed=False,
                additional_protocol_fits=90,
                post_assessment_diagnostic=True,
            ),
        )
        print("Semantic audit:", json.dumps(history, indent=2), flush=True)
