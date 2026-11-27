# Loan Approval Prediction Platform

Production-grade microservices platform serving a stacked scikit-learn loan approval classifier behind an authenticated FastAPI gateway, PostgreSQL audit log, and Nginx reverse proxy.

## Architecture Overview

```text
Client / Postman / k6
        │
        ▼ (ports 80 / 443 only)
┌──────────────────┐
│      Nginx       │  Rate limit (10r/s, burst 20), security headers, 1MB body cap
└────────┬─────────┘
         │ edge_net
         ▼
┌──────────────────┐     internal_net     ┌────────────────────┐
│   backend-api    │─────────────────────▶│     ml-service     │
│ FastAPI + Async  │  POST /internal/score│ FastAPI + Gunicorn │
│ SQLAlchemy 2.0   │  GET  /internal/ready│ scikit-learn 1.6.1 │
└────────┬─────────┘                      └─────────┬──────────┘
         │ internal_net                             │ outbound_net (prod) / local mount
         ▼                                          ▼
┌──────────────────┐                      ┌────────────────────┐
│   PostgreSQL 16  │                      │  S3 / Local Model  │
│  prediction_logs │                      │ SHA-256 verified   │
└──────────────────┘                      └────────────────────┘
```

### Model & Underwriting Policy

- **Model**: Stacking Meta-Classifier (`GradientBoosting` + `RandomForest` + `DecisionTree` -> `LogisticRegression`), trained on 11 applicant features (`artifacts/v1.0.0/feature_order.json`).
- **Validation Metrics (`v1.0.0`)**: Accuracy `0.9871`, Precision `0.9851`, Recall `0.9944`, F1 `0.9897`, ROC-AUC `0.9989`, PR-AUC `0.9993`.
- **Underwriting Tiers** (configurable via `APPROVAL_THRESHOLD=0.60`, `MANUAL_REVIEW_LOW=0.45`):
  - `approval_probability >= 0.60` -> `decision="Approved"`, `decision_tier="Auto-Approved"`
  - `0.45 <= approval_probability < 0.60` -> `decision="Rejected"`, `decision_tier="Manual-Review"`
  - `approval_probability < 0.45` -> `decision="Rejected"`, `decision_tier="Auto-Rejected"`

## Project Layout

```text
loan_prediction/
├── artifacts/
│   └── v1.0.0/
│       ├── loan_pipeline.joblib        # Serialized scikit-learn Pipeline
│       ├── feature_order.json          # Canonical 11-feature ordering
│       ├── metrics.json                # Evaluation metrics
│       └── manifest.json               # SHA-256 integrity manifest
├── ml-service/                         # Dedicated Python 3.13 ML inference service (:8001)
│   ├── app/                            # config, registry (local/S3 + SHA-256), schemas, main
│   ├── Dockerfile
│   └── requirements.txt
├── backend-api/                        # Public API gateway, underwriting & persistence (:8000)
│   ├── app/                            # core, db (SQLAlchemy + Alembic), schemas, services, routes
│   ├── Dockerfile
│   └── requirements.txt
├── infra/
│   ├── docker-compose.yml              # Production EC2 stack (ECR images, S3 artifacts, isolated nets)
│   ├── docker-compose.local.yml        # Local dev override (local builds + read-only artifact mount)
│   ├── nginx/nginx.conf                # Reverse proxy, rate limiting, security headers
│   └── .env.example                    # Environment template (no real secrets)
├── scripts/
│   └── package_artifacts.py            # Generates SHA-256 manifest.json & optionally uploads to S3
├── tests/
│   ├── test_ml_service.py              # ML service unit/integration tests
│   ├── test_backend_api.py             # Backend API unit/integration tests (isolated SQLite + mocked ML)
│   └── load_test.js                    # k6 load test (50 VUs, 30s, p95 < 200ms)
├── postman/
│   ├── loan_approval.collection.json   # Postman v2.1 collection (10 automated test requests)
│   └── ec2.environment.json            # Environment template for EC2/local testing
└── .github/workflows/ci-cd.yml         # CI (ruff + pytest), ECR build/push, EC2 deploy
```

## Local Quickstart

### 1. Generate SHA-256 Artifact Manifest

```bash
python scripts/package_artifacts.py --artifact-dir artifacts/v1.0.0 --version v1.0.0
```

This computes SHA-256 digests for `loan_pipeline.joblib`, `feature_order.json`, and `metrics.json` and writes `artifacts/v1.0.0/manifest.json`.

### 2. Configure Local Environment

Copy the environment template and set local placeholder secrets:

```bash
cp infra/.env.example infra/.env
```

Ensure `API_KEY`, `POSTGRES_PASSWORD`, and `DATABASE_URL` in `infra/.env` match your local values.

### 3. Build and Run with Docker Compose

```bash
docker compose --env-file infra/.env -f infra/docker-compose.yml -f infra/docker-compose.local.yml up --build
```

Verify health once all containers report healthy:

```bash
curl -s http://localhost/health
```

### 4. API Endpoints

All `/api/v1/*` endpoints require the `X-API-Key` header.

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Checks PostgreSQL (`SELECT 1`) and `ml-service` (`/internal/ready`) |
| `POST` | `/api/v1/predict` | `X-API-Key` | Scores a single loan application and persists an audit record |
| `POST` | `/api/v1/predict/batch` | `X-API-Key` | Scores up to 500 applications in a single request |
| `GET` | `/api/v1/predictions/{prediction_id}` | `X-API-Key` | Retrieves a persisted prediction record and its input payload |
| `GET` | `/api/v1/analytics/summary` | `X-API-Key` | Returns volume, approval rate, manual review rate, avg CIBIL, and p95 latency |

Example prediction request:

```bash
curl -X POST http://localhost/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <YOUR_API_KEY>" \
  -d '{
    "cibil_score": 778,
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000
  }'
```

## Testing & Verification

### Unit & Integration Tests (`pytest`)

```bash
pytest tests/test_ml_service.py tests/test_backend_api.py -v
```

- `tests/test_ml_service.py` validates `/internal/ready`, feature ordering invariance, null imputation, `X-Request-ID` propagation, SHA-256 tamper detection, and synchronous `/internal/score` execution. It uses `./artifacts/v1.0.0/loan_pipeline.joblib` when loadable in the local Python/scikit-learn runtime and falls back to a synthetic scikit-learn pipeline otherwise.
- `tests/test_backend_api.py` runs against an isolated async SQLite database with a stubbed `MLServiceClient` (no live PostgreSQL or AWS required).

### Load Testing (`k6`)

```bash
k6 run -e BASE_URL=http://localhost -e API_KEY=<YOUR_API_KEY> tests/load_test.js
```

> **Note:** `infra/nginx/nginx.conf` enforces a default rate limit of `10 req/s` (`burst=20`). To benchmark raw application throughput at 50 VUs, target the backend service on a staging network or temporarily raise the Nginx rate limit during load-test windows.

### Postman Collection

1. Import `postman/loan_approval.collection.json` and `postman/ec2.environment.json` into Postman.
2. Update `base_url` (e.g., `http://localhost` for local or `https://api.example.com` for EC2) and `api_key`.
3. Run the collection with Postman Collection Runner (request #2 automatically stores `prediction_id` for request #9).

## Production AWS Deployment (EC2 + S3 + ECR)

### 1. Provision AWS Resources

1. **S3 Bucket**: Create a private S3 bucket (e.g., `loan-approval-ml-2store-artifacts`) for versioned model artifacts.
2. **ECR Repositories**: Create two private ECR repositories (`loan-ml-service` and `loan-backend-api`).
3. **EC2 IAM Instance Profile**: Attach an IAM role to the EC2 instance with:
   - `s3:GetObject` / `s3:ListBucket` on `arn:aws:s3:::<bucket>/models/*`
   - `ecr:GetAuthorizationToken`, `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`
   - Never place static AWS access keys in `.env` or Docker images.
4. **Security Group**: Allow inbound TCP `80` and `443` (plus `22` restricted to your admin IP / CI runner). Keep ports `5432`, `8000`, and `8001` closed externally.

### 2. Publish Model Artifacts to S3

```bash
python scripts/package_artifacts.py \
  --artifact-dir artifacts/v1.0.0 \
  --version v1.0.0 \
  --s3-bucket <YOUR_S3_BUCKET> \
  --aws-region ap-southeast-1 \
  --upload
```

This uploads `loan_pipeline.joblib`, `feature_order.json`, `metrics.json`, and `manifest.json` to `s3://<YOUR_S3_BUCKET>/models/v1.0.0/`.

### 3. Configure EC2 Host

On the EC2 instance (with Docker and Docker Compose plugin installed):

1. Clone or sync the repository (default deploy path `/home/ubuntu/loan-approval`) and create `infra/.env` from `infra/.env.example`:
   - `ARTIFACT_SOURCE=s3`
   - `S3_BUCKET=<YOUR_S3_BUCKET>`
   - `MODEL_VERSION=v1.0.0`
   - `VERIFY_CHECKSUM=true`
   - `ECR_REGISTRY=<ACCOUNT_ID>.dkr.ecr.<REGION>.amazonaws.com`
   - Strong random `API_KEY` and `POSTGRES_PASSWORD`
2. Enable HTTPS by provisioning Let's Encrypt certificates and uncommenting the port `443` server block in `infra/nginx/nginx.conf`.

### 4. CI/CD Deployment (GitHub Actions)

Configure the following GitHub Repository Secrets and Variables for `.github/workflows/ci-cd.yml`:

- **Secrets**: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (IAM user `github-ecr-pusher`, ECR push only), `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY`
- **Variables (optional overrides)**: `AWS_REGION` (default `ap-southeast-1`), `ML_IMAGE_REPO` (default `loan-ml-service`), `BACKEND_IMAGE_REPO` (default `loan-backend-api`), `EC2_APP_DIR` (default `/home/ubuntu/loan-approval`)

Pushes to `main` automatically run `ruff check` and `pytest`, build and push immutable Docker images to ECR, SSH into EC2 to pull and restart `infra/docker-compose.yml`, and verify `GET /health`.
