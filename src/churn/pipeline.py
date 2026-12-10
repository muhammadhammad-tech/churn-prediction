"""Model pipelines.

Preprocessing lives inside the scikit-learn Pipeline, so the exact same
transformations run in training, cross-validation and the API. The scaler is
re-fitted inside every CV fold, which avoids leakage from validation data.
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import CATEGORICAL, NUMERICAL, RANDOM_STATE


def make_preprocessor(categorical=CATEGORICAL, numerical=NUMERICAL) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numerical),
        ]
    )


def make_logistic_regression(categorical=CATEGORICAL, numerical=NUMERICAL) -> Pipeline:
    """The production model: chosen because it matched every complex model in CV."""
    return Pipeline(
        [
            ("preprocess", make_preprocessor(categorical, numerical)),
            ("model", LogisticRegression(C=1.0, max_iter=2000)),
        ]
    )


def make_random_forest(categorical=CATEGORICAL, numerical=NUMERICAL) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(categorical, numerical)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300, min_samples_leaf=50, n_jobs=-1, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def make_lightgbm(categorical=CATEGORICAL, numerical=NUMERICAL) -> Pipeline:
    import lightgbm as lgb  # optional dependency, only needed for experiments

    return Pipeline(
        [
            ("preprocess", make_preprocessor(categorical, numerical)),
            (
                "model",
                lgb.LGBMClassifier(
                    n_estimators=600,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=200,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=5,
                    verbose=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
