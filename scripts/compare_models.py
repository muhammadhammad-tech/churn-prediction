"""Model selection experiment: compares candidates with 5-fold stratified CV.

Usage:  python scripts/compare_models.py --data data/train.csv
Writes reports/model_comparison.md. Takes a few minutes (Random Forest is slow).
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn import config
from churn.data import load_csv
from churn.pipeline import make_lightgbm, make_logistic_regression, make_random_forest

ALL_CAT = config.CATEGORICAL + ["PaperlessBilling", "MultiDeviceAccess", "DeviceRegistered"]
ALL_NUM = config.NUMERICAL + ["TotalCharges"]

CANDIDATES = {
    "Logistic Regression, all 19 features (original baseline)": (
        lambda: make_logistic_regression(ALL_CAT, ALL_NUM),
        ALL_CAT + ALL_NUM,
    ),
    "Logistic Regression, 15 selected features (final)": (make_logistic_regression, config.FEATURES),
    "Random Forest, 300 trees": (lambda: make_random_forest(ALL_CAT, ALL_NUM), ALL_CAT + ALL_NUM),
    "LightGBM, regularised": (lambda: make_lightgbm(ALL_CAT, ALL_NUM), ALL_CAT + ALL_NUM),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=config.DATA_DIR / "train.csv")
    args = parser.parse_args()

    df = load_csv(args.data)
    y = df[config.TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    rows = []
    for name, (factory, cols) in CANDIDATES.items():
        start = time.time()
        scores = cross_val_score(factory(), df[cols], y, cv=cv, scoring="roc_auc")
        rows.append(
            {
                "Model": name,
                "CV ROC-AUC": f"{np.mean(scores):.4f} ± {np.std(scores):.4f}",
                "Train time (5 folds)": f"{time.time() - start:.0f}s",
            }
        )
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows).to_markdown(index=False)
    config.REPORT_DIR.mkdir(exist_ok=True)
    (config.REPORT_DIR / "model_comparison.md").write_text(
        "# Model comparison (5-fold stratified CV, 243,787 rows)\n\n" + table + "\n"
    )


if __name__ == "__main__":
    main()
