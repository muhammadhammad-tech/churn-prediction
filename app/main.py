"""REST API serving churn predictions.

Run locally:  uvicorn app.main:app --reload
Docs:         http://localhost:8000/docs
"""

from typing import Literal

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from churn import __version__
from churn.predict import load_model, predict_proba, risk_tier

app = FastAPI(
    title="Churn Prediction API",
    description="Scores streaming subscribers by their probability of cancelling next month.",
    version=__version__,
)


class Customer(BaseModel):
    """One subscriber. Invalid values are rejected with HTTP 422 before they reach the model."""

    CustomerID: str = Field(..., examples=["CB6SXPNVZA"])
    AccountAge: int = Field(..., ge=0, le=600, description="Months since sign-up")
    MonthlyCharges: float = Field(..., ge=0)
    ViewingHoursPerWeek: float = Field(..., ge=0, le=168)
    AverageViewingDuration: float = Field(..., ge=0, description="Minutes per session")
    ContentDownloadsPerMonth: int = Field(..., ge=0)
    UserRating: float = Field(..., ge=1, le=5)
    SupportTicketsPerMonth: int = Field(..., ge=0)
    WatchlistSize: int = Field(..., ge=0)
    SubscriptionType: Literal["Basic", "Standard", "Premium"]
    PaymentMethod: Literal["Electronic check", "Credit card", "Bank transfer", "Mailed check"]
    ContentType: Literal["Movies", "TV Shows", "Both"]
    GenrePreference: Literal["Action", "Comedy", "Drama", "Fantasy", "Sci-Fi"]
    Gender: Literal["Male", "Female"]
    ParentalControl: Literal["Yes", "No"]
    SubtitlesEnabled: Literal["Yes", "No"]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "CustomerID": "CB6SXPNVZA",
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
            ]
        }
    }


class Prediction(BaseModel):
    CustomerID: str
    churn_probability: float
    risk_tier: Literal["high", "medium", "low"]


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=10_000)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send visitors of the bare URL to the interactive docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    _, meta = load_model()
    return {
        "status": "ok",
        "model": meta["model"],
        "trained_at": meta["trained_at"],
        "holdout_roc_auc": round(meta["holdout"]["roc_auc"], 4),
    }


def _score(customers: list[Customer]) -> list[Prediction]:
    _, meta = load_model()
    df = pd.DataFrame([c.model_dump() for c in customers])
    probs = predict_proba(df)
    return [
        Prediction(
            CustomerID=cid,
            churn_probability=round(float(p), 4),
            risk_tier=risk_tier(p, meta["risk_thresholds"]),
        )
        for cid, p in zip(df["CustomerID"], probs, strict=True)
    ]


@app.post("/predict")
def predict(customer: Customer) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch")
def predict_batch(request: BatchRequest) -> list[Prediction]:
    return _score(request.customers)
