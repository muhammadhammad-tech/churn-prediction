# Deploying to Google Cloud Run

The `Deploy` workflow builds the Docker image, pushes it to Artifact Registry and
deploys it to Cloud Run in Frankfurt (`europe-west3`) every time CI passes on `main`.
GitHub authenticates through **Workload Identity Federation**: GitHub gets a
short-lived token per run, so no service-account key is ever stored as a secret.

Cloud Run's free tier (2 million requests per month) covers a portfolio project.
Set a budget alert anyway.

## One-time setup (about 15 minutes)

Install the [gcloud CLI](https://cloud.google.com/sdk/docs/install), then run:

```bash
PROJECT_ID=your-project-id
GITHUB_REPO=your-github-user/churn-prediction
gcloud config set project $PROJECT_ID
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format='value(projectNumber)')

# 1. Enable services
gcloud services enable run.googleapis.com artifactregistry.googleapis.com iamcredentials.googleapis.com

# 2. Docker repository
gcloud artifacts repositories create ml --repository-format=docker --location=europe-west3

# 3. Deploy service account with only the roles it needs
gcloud iam service-accounts create github-deployer
SA=github-deployer@$PROJECT_ID.iam.gserviceaccount.com
for ROLE in roles/run.admin roles/artifactregistry.writer roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding $PROJECT_ID --member="serviceAccount:$SA" --role=$ROLE
done

# 4. Workload Identity Federation: trust only your repository
gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github-provider \
  --location=global --workload-identity-pool=github \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository=='$GITHUB_REPO'"
gcloud iam service-accounts add-iam-policy-binding $SA \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/$GITHUB_REPO"

echo "GCP_WIF_PROVIDER = projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/github-provider"
echo "GCP_DEPLOY_SA    = $SA"
```

## GitHub settings

In the repository, open **Settings → Secrets and variables → Actions → Variables** and add:

| Variable | Value |
|---|---|
| `GCP_PROJECT_ID` | your project ID |
| `GCP_WIF_PROVIDER` | printed by the last command |
| `GCP_DEPLOY_SA` | printed by the last command |

Push to `main`. When CI passes, the Deploy workflow runs and prints the service URL.
Open `<URL>/docs` to try the API in the browser.

## Updating the model

1. Retrain locally: `make train` (needs `data/train.csv`).
2. Commit `models/model.joblib` and `models/metadata.json`.
3. Push. CI's quality gate rejects the model if holdout ROC-AUC is below 0.74 or the
   top-20% capture rate is below 40%. Otherwise it deploys automatically.
