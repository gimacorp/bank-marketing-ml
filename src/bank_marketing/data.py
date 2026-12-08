"""Pre-call features, fold-local transforms and chronological windows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from .constants import GAP, RAW_SHA256
from .io import digest


def load_dataset(path: Path):
    """Read the verified source CSV and construct the pre-call feature schema."""
    assert digest(path) == RAW_SHA256
    raw = pd.read_csv(path, sep=";")
    assert raw.shape == (41188, 21) and set(raw.y) == {"yes", "no"}
    X = raw.drop(columns=["y", "duration"]).copy()
    X["pdays_recorded"] = (X.pdays != 999).astype(int)
    X["pdays"] = X.pdays.replace(999, np.nan)
    group = pd.util.hash_pandas_object(raw.drop(columns=["y", "duration"]), index=False).to_numpy()
    y = (raw.y == "yes").astype(int).to_numpy()
    boundary = int(0.8 * len(raw))
    dev = np.arange(boundary - GAP)
    test = np.arange(boundary, len(raw))
    return (raw, X, y, group, dev, test)


def make_preprocessor(X):
    cats = list(X.select_dtypes("object").columns)
    nums = [c for c in X if c not in cats]
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), nums),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
                cats,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def forward_windows(dev, groups, scheme):
    n = len(dev)
    size = int((0.16 if scheme == "tuning" else 0.12) * n)
    offset = int(0.06 * n) if scheme == "B" else 0
    end = n - offset
    folds = []
    for k in range(3):
        start = end - (3 - k) * size
        va = dev[start : start + size]
        before = dev[: start - GAP]
        tr = before[~np.isin(groups[before], groups[va])]
        assert tr.max() + GAP < va.min()
        assert not set(groups[tr]) & set(groups[va])
        folds.append((f"{scheme}{k + 1}", tr, va, len(before) - len(tr)))
    return folds


def variant_windows(dev, groups, validation_fraction=0.12, gap=50, purge=True):
    size = int(validation_fraction * len(dev))
    out = []
    for scheme, offset in [("A", 0), ("B", int(0.06 * len(dev)))]:
        end = len(dev) - offset
        for k in range(3):
            start = end - (3 - k) * size
            va = dev[start : start + size]
            before = dev[: start - gap]
            tr = before[~np.isin(groups[before], groups[va])] if purge else before
            assert tr.max() < va.min()
            out.append((f"{scheme}{k + 1}", tr, va, len(before) - len(tr)))
    return out
