"""Quality gate: CI fails if the committed model is worse than agreed thresholds."""

import json

import joblib

from churn import config

MIN_HOLDOUT_AUC = 0.74
MIN_TOP20_CAPTURE = 0.40


def test_committed_model_meets_quality_bar():
    meta = json.loads(config.METADATA_PATH.read_text())
    assert meta["holdout"]["roc_auc"] >= MIN_HOLDOUT_AUC
    top20 = next(t for t in meta["holdout"]["targeting"] if t["top_fraction"] == 0.2)
    assert top20["churners_captured"] >= MIN_TOP20_CAPTURE


def test_committed_model_uses_configured_features():
    model = joblib.load(config.MODEL_PATH)
    expected = set(config.FEATURES)
    assert set(model.feature_names_in_) == expected
