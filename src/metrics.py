"""Ranking metrics for a 1% analyst review budget. Accuracy is not used."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import ALERT_FRACTION


def evaluate_scores(name, y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    k = int(np.ceil(ALERT_FRACTION * len(y_true)))
    top_idx = np.argsort(scores)[::-1][:k]
    return {
        "Detector": name,
        "PR-AUC": float(average_precision_score(y_true, scores)),
        "ROC-AUC": float(roc_auc_score(y_true, scores)),
        "Precision@1%": float(y_true[top_idx].mean()),
        "Recall@1%": float(y_true[top_idx].sum() / y_true.sum()),
    }


def operating_point(y_true, scores, fraction=ALERT_FRACTION):
    """Flag the top fraction of scores. Ties at the cutoff are included."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    k = int(np.ceil(fraction * len(y_true)))
    threshold = np.sort(scores)[::-1][k - 1]
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    return {
        "alerts": int(pred.sum()),
        "budget": k,
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
