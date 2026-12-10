"""Metrics that matter to the business, not only to the leaderboard."""

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def capture_at(y_true, y_prob, top_fraction: float) -> dict:
    """If we contact the top X% riskiest customers, how many churners do we reach?"""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_prob))
    n = max(1, int(round(top_fraction * len(y_true))))
    hits = y_true[order][:n]
    precision = hits.mean()
    return {
        "top_fraction": top_fraction,
        "churners_captured": float(hits.sum() / y_true.sum()),
        "precision": float(precision),
        "lift": float(precision / y_true.mean()),
    }


def evaluate(y_true, y_prob) -> dict:
    y_true = np.asarray(y_true)
    base_rate = y_true.mean()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "brier_baseline": float(brier_score_loss(y_true, np.full(len(y_true), base_rate))),
        "churn_rate": float(base_rate),
        "targeting": [capture_at(y_true, y_prob, f) for f in (0.1, 0.2, 0.3)],
    }
