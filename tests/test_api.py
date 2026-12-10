from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability_and_tier(valid_customer):
    r = client.post("/predict", json=valid_customer)
    assert r.status_code == 200
    body = r.json()
    assert body["CustomerID"] == valid_customer["CustomerID"]
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_tier"] in {"high", "medium", "low"}


def test_invalid_category_rejected(valid_customer):
    valid_customer["SubscriptionType"] = "Platinum"
    assert client.post("/predict", json=valid_customer).status_code == 422


def test_out_of_range_rating_rejected(valid_customer):
    valid_customer["UserRating"] = 9
    assert client.post("/predict", json=valid_customer).status_code == 422


def test_model_behaves_sensibly(valid_customer):
    """A new, disengaged customer with many tickets should score riskier than a loyal one."""
    risky = {
        **valid_customer,
        "CustomerID": "R",
        "AccountAge": 2,
        "ViewingHoursPerWeek": 2,
        "AverageViewingDuration": 10,
        "ContentDownloadsPerMonth": 0,
        "SupportTicketsPerMonth": 9,
    }
    loyal = {
        **valid_customer,
        "CustomerID": "L",
        "AccountAge": 110,
        "ViewingHoursPerWeek": 38,
        "AverageViewingDuration": 170,
        "ContentDownloadsPerMonth": 45,
        "SupportTicketsPerMonth": 0,
    }
    r = client.post("/predict/batch", json={"customers": [risky, loyal]})
    assert r.status_code == 200
    risky_p, loyal_p = (p["churn_probability"] for p in r.json())
    assert risky_p > loyal_p
    assert r.json()[0]["risk_tier"] == "high"
