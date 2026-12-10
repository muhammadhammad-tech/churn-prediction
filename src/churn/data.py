"""Loading and validating raw data."""

from pathlib import Path

import pandas as pd

from churn.config import ALLOWED_VALUES, FEATURES, ID_COL, NUMERICAL, TARGET


class DataValidationError(ValueError):
    """Raised when input data does not match the expected schema."""


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Fail fast on schema problems instead of training a silently broken model."""
    required = FEATURES + [ID_COL] + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")

    nulls = df[required].isna().sum()
    if nulls.any():
        raise DataValidationError(f"Null values found: {nulls[nulls > 0].to_dict()}")

    if df[ID_COL].duplicated().any():
        raise DataValidationError("Duplicate CustomerID values found")

    for col in NUMERICAL:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column {col} must be numeric")
        if (df[col] < 0).any():
            raise DataValidationError(f"Column {col} has negative values")

    for col, allowed in ALLOWED_VALUES.items():
        unknown = set(df[col].unique()) - allowed
        if unknown:
            raise DataValidationError(f"Unknown values in {col}: {sorted(unknown)}")

    if require_target and not set(df[TARGET].unique()) <= {0, 1}:
        raise DataValidationError("Target must be binary 0/1")

    return df
