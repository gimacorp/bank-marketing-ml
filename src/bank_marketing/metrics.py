"""Ranking, probability, operating-point and subgroup metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y, p):
    return dict(
        ap=float(average_precision_score(y, p)),
        auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        logloss=float(log_loss(y, p, labels=[0, 1])),
        prevalence=float(np.mean(y)),
    )


def decision_metrics(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        threshold=float(threshold),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        accuracy=float(accuracy_score(y, pred)),
        contact_fraction=float(pred.mean()),
    )


def capacity_metrics(y, p, fraction=0.2):
    k = int(np.ceil(len(y) * fraction))
    order = np.lexsort((np.arange(len(y)), -np.asarray(p)))[:k]
    precision = float(np.mean(np.asarray(y)[order]))
    positives = int(np.asarray(y)[order].sum())
    return dict(
        selected_rows=k,
        positives=positives,
        precision=precision,
        recall=float(positives / np.sum(y)),
        lift=float(precision / np.mean(y)),
        capacity_fraction=fraction,
    )


def slices(X, y, p, rows, threshold):
    data = X.iloc[rows].reset_index(drop=True)
    out = []
    masks = {
        "all": np.ones(len(rows), dtype=bool),
        "age < 30": data.age.lt(30).to_numpy(),
        "age 30-59": data.age.between(30, 59).to_numpy(),
        "age >= 60": data.age.ge(60).to_numpy(),
        "pdays != 999": data.pdays_recorded.eq(1).to_numpy(),
        "pdays = 999": data.pdays_recorded.eq(0).to_numpy(),
        "previous > 0": data.previous.gt(0).to_numpy(),
        "previous = 0": data.previous.eq(0).to_numpy(),
        "previous > 0 & pdays = 999": (data.previous.gt(0) & data.pdays_recorded.eq(0)).to_numpy(),
        "cellular": data.contact.eq("cellular").to_numpy(),
        "telephone": data.contact.eq("telephone").to_numpy(),
    }
    for label, mask in masks.items():
        yy = np.asarray(y)[mask]
        pp = np.asarray(p)[mask]
        if len(yy) == 0:
            continue
        mm = (
            metrics(yy, pp)
            if len(np.unique(yy)) == 2
            else {
                "ap": None,
                "auc": None,
                "brier": float(brier_score_loss(yy, pp)),
                "logloss": float(log_loss(yy, pp, labels=[0, 1])),
                "prevalence": float(yy.mean()),
            }
        )
        out.append(
            dict(
                slice=label,
                n=len(yy),
                positives=int(yy.sum()),
                **mm,
                **{
                    k: v
                    for k, v in decision_metrics(yy, pp, threshold).items()
                    if k in ["precision", "recall", "f1", "contact_fraction"]
                },
            )
        )
    return pd.DataFrame(out)
