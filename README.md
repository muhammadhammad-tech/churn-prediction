# Customer Churn Prediction: from notebook to deployed API

Predicts which subscribers of a video-streaming service will cancel next month, then
serves those predictions as a tested, containerised REST API that GitHub Actions
deploys to Google Cloud Run.

**Data:** 243,787 labelled subscriptions with 19 features
([Coursera Data Science Coding Challenge](data/README.md)). 18.1% of customers churned.

## Results

| Metric (20% untouched holdout) | Value |
|---|---|
| ROC-AUC | **0.755** |
| 5-fold CV ROC-AUC (full training set) | 0.750 ± 0.001 |
| Brier score (lower is better) | 0.129, vs 0.148 for always guessing the base rate |
| Top 20% riskiest customers | capture **45.6%** of all churners, 2.3× better than random |
| Top 10% riskiest customers | 48.7% actually churn (base rate is 18.1%) |

### Model selection

| Model | CV ROC-AUC | Train time (5 folds) |
|---|---|---|
| Logistic Regression, all 19 features (original baseline) | 0.7501 ± 0.0012 | 3s |
| **Logistic Regression, 15 selected features (final)** | **0.7501 ± 0.0012** | **3s** |
| Random Forest, 300 trees | 0.7437 ± 0.0010 | 186s |
| LightGBM, regularised | 0.7480 ± 0.0011 | 26s |

Tree ensembles did **not** beat logistic regression. Spline features, pairwise
interactions and an LR + LightGBM blend also stayed at about 0.750. The churn signal
in this data is additive, so the simplest model is also the best one. It is
interpretable, trains in about a second, and is a 6 KB artifact.

### What drives churn (standardised coefficients)

| Raises churn risk | Lowers churn risk |
|---|---|
| Higher monthly charges (+0.30) | Longer tenure (−0.59) |
| More support tickets (+0.25) | Longer viewing sessions (−0.44) |
| Comedy / Sci-Fi preference (+0.20) | More downloads (−0.39) |
| Electronic check payment (+0.11) | More viewing hours (−0.38) |
| | Premium tier (−0.27) |

Full list: [`reports/coefficients.csv`](reports/coefficients.csv)

## Architecture

```
data/train.csv ──► validate ──► sklearn Pipeline (OneHot + Scaler + LogisticRegression)
                                   │
                    5-fold CV + 20% holdout ──► models/model.joblib + metadata.json
                                   │
          git push ──► GitHub Actions CI: ruff ─► pytest (16 tests + quality gate) ─► docker build + smoke test
                                   │
                       on success ─► Deploy: Artifact Registry ─► Cloud Run (europe-west3) ─► /health check
```

## Quick start

```bash
make install            # dependencies
make train              # train and save the model (needs data/train.csv)
make test               # 16 tests: data validation, pipeline, API, model quality gate
make serve              # API docs at http://localhost:8000/docs
make docker             # same API in a container on :8080
```

Example request:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @tests/sample_request.json
# {"CustomerID":"CB6SXPNVZA","churn_probability":0.2392,"risk_tier":"medium"}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness check plus model version and holdout AUC |
| `POST /predict` | one customer → probability and risk tier (high = top 10%, medium = next 20%) |
| `POST /predict/batch` | up to 10,000 customers per call |

## Project layout

```
src/churn/        config, data validation, pipeline, training, evaluation, scoring
app/main.py       FastAPI service with Pydantic input validation
scripts/          model comparison experiment
tests/            pytest suite (runs on synthetic data, so CI needs no private data)
models/           trained artifact + metadata (data hash, metrics, versions)
.github/workflows CI (lint, test, quality gate, Docker smoke test) and CD (Cloud Run)
docs/             DEPLOY.md (cloud setup)
```

Cloud deployment setup: [docs/DEPLOY.md](docs/DEPLOY.md)
