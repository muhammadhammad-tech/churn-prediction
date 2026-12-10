"""Shared fixtures.

CI has no access to the real dataset (it is not committed), so pipeline tests
run on a small synthetic dataset with the same schema and a planted signal.
"""

import numpy as np
import pandas as pd
import pytest

from churn.config import ALLOWED_VALUES


def make_synthetic(n: int = 3000, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "AccountAge": rng.integers(1, 120, n),
            "MonthlyCharges": rng.uniform(5, 20, n),
            "ViewingHoursPerWeek": rng.uniform(1, 40, n),
            "AverageViewingDuration": rng.uniform(5, 180, n),
            "ContentDownloadsPerMonth": rng.integers(0, 50, n),
            "UserRating": rng.uniform(1, 5, n),
            "SupportTicketsPerMonth": rng.integers(0, 10, n),
            "WatchlistSize": rng.integers(0, 25, n),
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "MultiDeviceAccess": rng.choice(["Yes", "No"], n),
            "DeviceRegistered": rng.choice(["TV", "Mobile", "Tablet", "Computer"], n),
        }
    )
    for col, values in ALLOWED_VALUES.items():
        df[col] = rng.choice(sorted(values), n)
    df["TotalCharges"] = df["AccountAge"] * df["MonthlyCharges"]
    df["CustomerID"] = [f"C{i:07d}" for i in range(n)]
    if with_target:
        logit = -1.5 - 0.03 * (df["AccountAge"] - 60) + 0.25 * (df["SupportTicketsPerMonth"] - 4.5)
        df["Churn"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture
def valid_customer() -> dict:
    return {
        "CustomerID": "TEST000001",
        "AccountAge": 20,
        "MonthlyCharges": 11.06,
        "ViewingHoursPerWeek": 36.8,
        "AverageViewingDuration": 63.5,
        "ContentDownloadsPerMonth": 10,
        "UserRating": 2.2,
        "SupportTicketsPerMonth": 4,
        "WatchlistSize": 3,
        "SubscriptionType": "Premium",
        "PaymentMethod": "Mailed check",
        "ContentType": "Both",
        "GenrePreference": "Sci-Fi",
        "Gender": "Male",
        "ParentalControl": "No",
        "SubtitlesEnabled": "No",
    }
