"""Scoring: shared by the batch CLI and the API.

Usage:  python -m churn.predict --data data/test.csv --out reports/predictions.csv
"""

import argparse
import json
from functools import lru_cache

import joblib
import pandas as pd

from churn import config
from churn.data import load_csv, validate


@lru_cache(maxsize=1)
def load_model(model_path=config.MODEL_PATH, metadata_path=config.METADATA_PATH):
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text())
    return model, metadata


def risk_tier(prob: float, thresholds: dict) -> str:
    if prob >= thresholds["high"]:
        return "high"
    if prob >= thresholds["medium"]:
        return "medium"
    return "low"


def predict_proba(df: pd.DataFrame) -> pd.Series:
    model, _ = load_model()
    return pd.Series(model.predict_proba(df[config.FEATURES])[:, 1], index=df.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=config.DATA_DIR / "test.csv")
    parser.add_argument("--out", default=config.REPORT_DIR / "predictions.csv")
    args = parser.parse_args()

    df = validate(load_csv(args.data), require_target=False)
    out = pd.DataFrame({config.ID_COL: df[config.ID_COL], "predicted_probability": predict_proba(df)})
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out):,} predictions to {args.out}")


if __name__ == "__main__":
    main()
