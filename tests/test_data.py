import pytest

from churn.data import DataValidationError, validate


def test_valid_data_passes(synthetic_df):
    assert validate(synthetic_df) is synthetic_df


def test_missing_column_fails(synthetic_df):
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate(synthetic_df.drop(columns=["AccountAge"]))


def test_nulls_fail(synthetic_df):
    synthetic_df.loc[0, "MonthlyCharges"] = None
    with pytest.raises(DataValidationError, match="Null"):
        validate(synthetic_df)


def test_unknown_category_fails(synthetic_df):
    synthetic_df.loc[0, "SubscriptionType"] = "Platinum"
    with pytest.raises(DataValidationError, match="Unknown values"):
        validate(synthetic_df)


def test_negative_numbers_fail(synthetic_df):
    synthetic_df.loc[0, "AccountAge"] = -1
    with pytest.raises(DataValidationError, match="negative"):
        validate(synthetic_df)


def test_duplicate_ids_fail(synthetic_df):
    synthetic_df.loc[1, "CustomerID"] = synthetic_df.loc[0, "CustomerID"]
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate(synthetic_df)


def test_scoring_data_needs_no_target(synthetic_df):
    validate(synthetic_df.drop(columns=["Churn"]), require_target=False)
