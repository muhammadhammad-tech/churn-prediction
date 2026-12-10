import json

import joblib
import numpy as np

from churn import config
from churn.evaluate import capture_at
from churn.train import train


def test_training_end_to_end(synthetic_df, tmp_path):
    data = tmp_path / "train.csv"
    synthetic_df.to_csv(data, index=False)
    model_path, meta_path = tmp_path / "model.joblib", tmp_path / "metadata.json"

    meta = train(data, model_path=model_path, metadata_path=meta_path, report_dir=tmp_path)

    assert model_path.exists() and meta_path.exists()
    assert json.loads(meta_path.read_text())["training_rows"] == len(synthetic_df)
    # The planted signal must be learned: clearly better than random (0.5).
    assert meta["holdout"]["roc_auc"] > 0.65
    assert meta["risk_thresholds"]["high"] > meta["risk_thresholds"]["medium"]

    model = joblib.load(model_path)
    probs = model.predict_proba(synthetic_df[config.FEATURES])[:, 1]
    assert np.all((probs >= 0) & (probs <= 1))


def test_capture_at_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.linspace(1, 0, 10)
    result = capture_at(y, scores, 0.2)
    assert result["churners_captured"] == 1.0
    assert result["precision"] == 1.0
    assert result["lift"] == 5.0
