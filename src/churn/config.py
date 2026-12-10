"""Single source of truth for column names, paths and settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

TARGET = "Churn"
ID_COL = "CustomerID"
RANDOM_STATE = 42

# Features the model uses. Dropped on purpose (see docs/INTERVIEW_GUIDE.md):
#   TotalCharges      -> exactly AccountAge * MonthlyCharges, adds no information
#   PaperlessBilling, MultiDeviceAccess, DeviceRegistered -> no signal in CV
CATEGORICAL = [
    "SubscriptionType",
    "PaymentMethod",
    "ContentType",
    "GenrePreference",
    "Gender",
    "ParentalControl",
    "SubtitlesEnabled",
]
NUMERICAL = [
    "AccountAge",
    "MonthlyCharges",
    "ViewingHoursPerWeek",
    "AverageViewingDuration",
    "ContentDownloadsPerMonth",
    "UserRating",
    "SupportTicketsPerMonth",
    "WatchlistSize",
]
FEATURES = CATEGORICAL + NUMERICAL

# All 19 raw input columns, used by the data validation step.
RAW_COLUMNS = FEATURES + [
    "TotalCharges",
    "PaperlessBilling",
    "MultiDeviceAccess",
    "DeviceRegistered",
]

ALLOWED_VALUES = {
    "SubscriptionType": {"Basic", "Standard", "Premium"},
    "PaymentMethod": {"Electronic check", "Credit card", "Bank transfer", "Mailed check"},
    "ContentType": {"Movies", "TV Shows", "Both"},
    "GenrePreference": {"Action", "Comedy", "Drama", "Fantasy", "Sci-Fi"},
    "Gender": {"Male", "Female"},
    "ParentalControl": {"Yes", "No"},
    "SubtitlesEnabled": {"Yes", "No"},
}
