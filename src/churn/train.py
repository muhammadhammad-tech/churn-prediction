"""Train the production model and save it with its metadata.

Usage:  python -m churn.train --data data/train.csv
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from churn import config
from churn.data import load_csv, validate
from churn.evaluate import evaluate
from churn.pipeline import make_logistic_regression


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def coefficients(pipe) -> pd.Series:
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    s = pd.Series(coefs, index=[n.split("__", 1)[1] for n in names])
    return s.reindex(s.abs().sort_values(ascending=False).index)


def train(
    data_path,
    model_path=config.MODEL_PATH,
    metadata_path=config.METADATA_PATH,
    report_dir=config.REPORT_DIR,
) -> dict:
    df = validate(load_csv(data_path))
    X, y = df[config.FEATURES], df[config.TARGET]

    # 1) Hold out 20% that the model never sees until the very end.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )

    # 2) 5-fold stratified CV on the development set: stable estimate + spread.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    oof = cross_val_predict(make_logistic_regression(), X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]
    fold_auc = [evaluate(y_dev.iloc[idx], oof[idx])["roc_auc"] for _, idx in cv.split(X_dev, y_dev)]

    # Risk tiers from out-of-fold scores: top 10% = high, next 20% = medium.
    high_cutoff = float(np.quantile(oof, 0.90))
    medium_cutoff = float(np.quantile(oof, 0.70))

    # 3) Fit on the dev set, score the untouched holdout once.
    holdout_model = make_logistic_regression().fit(X_dev, y_dev)
    holdout_metrics = evaluate(y_test, holdout_model.predict_proba(X_test)[:, 1])

    # 4) Production model: refit on all labelled data.
    final_model = make_logistic_regression().fit(X, y)

    metadata = {
        "model": "LogisticRegression",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_rows": int(len(df)),
        "data_sha256": file_sha256(data_path),
        "features": {"categorical": config.CATEGORICAL, "numerical": config.NUMERICAL},
        "cv_roc_auc_mean": float(np.mean(fold_auc)),
        "cv_roc_auc_std": float(np.std(fold_auc)),
        "holdout": holdout_metrics,
        "risk_thresholds": {"high": high_cutoff, "medium": medium_cutoff},
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2))

    report_dir.mkdir(parents=True, exist_ok=True)
    coefficients(final_model).round(4).rename("coefficient").to_csv(
        report_dir / "coefficients.csv", index_label="feature"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=config.DATA_DIR / "train.csv")
    args = parser.parse_args()
    meta = train(args.data)
    h = meta["holdout"]
    print(f"CV ROC-AUC      {meta['cv_roc_auc_mean']:.4f} ± {meta['cv_roc_auc_std']:.4f}")
    print(f"Holdout ROC-AUC {h['roc_auc']:.4f} | Brier {h['brier']:.4f} (baseline {h['brier_baseline']:.4f})")
    for t in h["targeting"]:
        print(
            f"Top {t['top_fraction']:.0%} riskiest -> {t['churners_captured']:.1%} of churners, "
            f"precision {t['precision']:.1%}, lift {t['lift']:.2f}x"
        )
    print(f"Saved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
