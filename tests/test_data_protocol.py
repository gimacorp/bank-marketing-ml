import numpy as np
import pandas as pd
import pytest

from bank_marketing.data import forward_windows, make_preprocessor, variant_windows
from bank_marketing.experiment import Experiment


def test_pre_call_schema_and_history_fields(dataset):
    raw, X, y, groups, dev, test = dataset
    assert raw.shape == (41188, 21)
    assert X.shape[1] == 20
    assert {"y", "duration"}.isdisjoint(X.columns)
    assert np.array_equal(X.pdays.isna(), raw.pdays.eq(999))
    assert np.array_equal(X.pdays_recorded, raw.pdays.ne(999).astype(int))
    assert (raw.iloc[test].previous.gt(0) & raw.iloc[test].pdays.eq(999)).sum() == 2009
    assert y[dev].sum() == 2100
    assert y[test].sum() == 2540
    assert len(groups) == len(y)


def test_chronological_boundaries_and_validation_reuse(dataset):
    _, _, _, groups, dev, test = dataset
    assert dev[-1] == 32899 and test[0] == 32950
    tuning = forward_windows(dev, groups, "tuning")
    common = forward_windows(dev, groups, "A") + forward_windows(dev, groups, "B")
    union = set(np.concatenate([va for _, _, va, _ in tuning]))
    appearances = np.concatenate([va for _, _, va, _ in common])
    assert len(appearances) == 23688 and len(set(appearances)) == 13818
    assert set(appearances) <= union
    for _, tr, va, _ in tuning + common:
        assert tr.max() + 50 < va.min()
        assert not set(groups[tr]) & set(groups[va])


def test_exact_tuple_purge_removes_matching_earlier_observation():
    dev = np.arange(500)
    groups = np.arange(500)
    first_validation_start = 500 - 3 * 80
    groups[5] = groups[first_validation_start]
    _, tr, va, purged = forward_windows(dev, groups, "tuning")[0]
    assert first_validation_start in va
    assert 5 not in tr
    assert purged == 1


def test_fold_local_imputation_and_unseen_category():
    train = pd.DataFrame(
        {
            "age": [20.0, 40.0],
            "pdays": [np.nan, np.nan],
            "pdays_recorded": [0, 0],
            "job": ["admin", "retired"],
        }
    )
    transform = make_preprocessor(train).fit(train)
    test = pd.DataFrame(
        {"age": [np.nan], "pdays": [np.nan], "pdays_recorded": [1], "job": ["unseen"]}
    )
    encoded = transform.transform(test)
    # Median is learned from the training rows; all-empty pdays is retained as zero.
    np.testing.assert_array_equal(encoded[0, :3], [30.0, 0.0, 1.0])
    np.testing.assert_array_equal(encoded[0, 3:], [0.0, 0.0])
    stats = transform.named_transformers_["numeric"].statistics_.copy()
    transform.transform(test.assign(age=1e9))
    np.testing.assert_array_equal(stats, transform.named_transformers_["numeric"].statistics_)


def test_gap_variants_keep_validation_rows_fixed(dataset):
    _, _, _, groups, dev, _ = dataset
    zero = variant_windows(dev, groups, gap=0)
    wide = variant_windows(dev, groups, gap=200)
    for a, b in zip(zero, wide, strict=True):
        np.testing.assert_array_equal(a[2], b[2])
        assert b[1].max() + 200 < b[2].min()


def test_experiment_instances_own_their_mutable_state(project, tmp_path):
    left = Experiment(project, tmp_path / "left")
    right = Experiment(project, tmp_path / "right")
    left.fit_log.append({"test": True})
    assert right.fit_log == []
    assert left.log_lock is not right.log_lock
    assert left.results_dir != right.results_dir
    with pytest.raises(ValueError, match="dedicated output"):
        Experiment(project, project)
