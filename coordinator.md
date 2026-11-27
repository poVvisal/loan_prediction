# AWS EC2 + S3 + PostgreSQL Deployment Checklist (Option B)

Use this checklist to provision everything external to the codebase (AWS resources, IAM role, S3 model artifacts, PostgreSQL connection strings, `.env` secrets, GitHub Actions secrets, and Postman variables).

> **Suggested AWS Region:** `ap-southeast-1` (Singapore) — keep S3, ECR, and EC2 in the **same region** so S3/ECR pulls are fast and incur zero cross-region data transfer fees.

---

## 1. Prerequisites & Local Tools
- [ ] AWS Account with IAM permissions to create S3, IAM Roles, ECR, and EC2
- [ ] AWS CLI v2 installed locally and logged in (`aws configure` or `aws sso login`)
- [ ] Exported artifacts from `loan_approval_model.ipynb` saved locally in `./artifacts/v1.0.0/`:
  - `loan_pipeline.joblib` (~3.79 MB, trained on Python 3.13.18 / scikit-learn 1.6.1 / pandas 2.2.3 / numpy 2.4.6)
  - `feature_order.json`
  - `metrics.json`

### Generate `manifest.json` (SHA-256 Checksum)
Run from your repo root before uploading to S3:
```bash
python scripts/package_artifacts.py --dir ./artifacts/v1.0.0 --version v1.0.0
```
*(Or manually get the hash with `sha256sum artifacts/v1.0.0/loan_pipeline.joblib`.)*

---

## 2. Amazon S3 Model Registry
1. Open **AWS Console → S3 → Create bucket**.
2. Settings:
   - **Bucket name:** `loan-approval-ml-artifacts-<your-unique-suffix>` *(must be globally unique)*
   - **Region:** `ap-southeast-1`
   - **Block Public Access:** **Block all public access** (checked)
   - **Bucket Versioning:** **Enable**
   - **Default encryption:** SSE-S3 (AES-256)
3. Upload `v1.0.0` artifacts:
```bash
aws s3 sync ./artifacts/v1.0.0/ s3://loan-approval-ml-2store-artifacts/models/v1.0.0/ --region ap-southeast-1
aws s3 ls s3://loan-approval-ml-2store-artifacts/models/v1.0.0/
```
- [ ] Confirmed all 4 files exist in `s3://loan-approval-ml-2store-artifacts/models/v1.0.0/` (`loan_pipeline.joblib`, `feature_order.json`, `metrics.json`, `manifest.json`)

---

## 3. Amazon ECR Repositories (Container Registry)
Create two private repositories in `ap-southeast-1`:
```bash
aws ecr create-repository --repository-name loan-ml-service --region ap-southeast-1
aws ecr create-repository --repository-name loan-backend-api --region ap-southeast-1
```
Record your registry URI:
- **AWS Account ID:** `241677373000`
- **ECR Registry URI:** `241677373000.dkr.ecr.ap-southeast-1.amazonaws.com`

*(Optional cost hygiene)*: In each ECR repo → **Lifecycle Policy**, expire untagged images after 1 day and keep only the last `5` tagged images.
- [ ] Both ECR repositories created

---

## 4. IAM Role & Instance Profile for EC2 (Zero Static Keys)
1. Open **IAM → Policies → Create policy → JSON**:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "S3ListModelsPrefix",
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::loan-approval-ml-2store-artifacts",
      "Condition": {
        "StringLike": { "s3:prefix": ["models/*"] }
      }
    },
    {
      "Sid": "S3ReadModelArtifacts",
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::loan-approval-ml-2store-artifacts/models/*"
    }
  ]
}
```
   - Save as: `LoanMLArtifactsReadOnly`
2. Open **IAM → Roles → Create role**:
   - **Trusted entity:** AWS service → **EC2**
   - **Attach policies:**
     1. `LoanMLArtifactsReadOnly` *(created above)*
     2. `AmazonEC2ContainerRegistryReadOnly` *(AWS managed — lets EC2 pull images from ECR)*
   - **Role name:** `LoanApprovalEC2Role`
- [ ] IAM Role `LoanApprovalEC2Role` created

---

## 5. AWS EC2 Instance Provisioning
1. Open **EC2 → Launch instances**:
   - **Name:** `loan-approval-prod`
   - **AMI:** Ubuntu Server 24.04 LTS (HVM), 64-bit (x86)
   - **Instance type:** `t3.medium` (2 vCPU, 4 GB RAM)
   - **Key pair:** Create/select `.pem` key (save locally and run `chmod 400 loan-approval.pem`)
   - **Storage:** `20 GiB` `gp3` SSD
   - **Advanced details → IAM instance profile:** Select `LoanApprovalEC2Role`
2. **Security Group (`loan-approval-sg`) Rules:**

| Direction | Type | Port | Source / Destination | Reason |
| :--- | :--- | :--- | :--- | :--- |
| Inbound | SSH | `22` | **My IP (`/32`)** | Admin SSH only |
| Inbound | HTTP | `80` | `0.0.0.0/0` | Nginx edge / Certbot ACME |
| Inbound | HTTPS | `443` | `0.0.0.0/0` | TLS API traffic |
| Outbound | All traffic | All | `0.0.0.0/0` | S3, ECR, apt updates |

> **DO NOT open ports `8000`, `8001`, or `5432`.** They stay internal to Docker.

3. **Elastic IP:**
   - Open **EC2 → Network & Security → Elastic IPs → Allocate Elastic IP**.
   - Click **Actions → Associate Elastic IP** → attach to `loan-approval-prod`.
   - Record **Elastic IP:** `<EC2_ELASTIC_IP>`
- [ ] EC2 instance running + Elastic IP attached + Security Group verified

### Bootstrap EC2 (Run Once Over SSH)
```bash
ssh -i ~/.ssh/loan-approval.pem ubuntu@<EC2_ELASTIC_IP>

# 1. System updates + Docker Engine & Compose v2
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y ca-certificates curl gnupg unzip
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL [https://download.docker.com/linux/ubuntu/gpg](https://download.docker.com/linux/ubuntu/gpg) | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] [https://download.docker.com/linux/ubuntu](https://download.docker.com/linux/ubuntu) $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker ubuntu

# 2. AWS CLI v2 (for ECR login + S3 verification)
curl "[https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip](https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip)" -o "awscliv2.zip"
unzip -q awscliv2.zip && sudo ./aws/install && rm -rf aws awscliv2.zip

# 3. Create deploy folder
mkdir -p ~/loan-approval/infra/nginx
```
Log out and SSH back in (`exit`, then reconnect) so the `docker` group applies, then verify IAM Instance Profile access:
```bash
aws s3 ls s3://loan-approval-ml-2store-artifacts/models/v1.0.0/
docker compose version
```
- [ ] Both commands succeeded with zero `~/.aws/credentials` file on EC2

---

## 6. PostgreSQL Connection Strings & Credential Generation

Generate strong URL-safe hex secrets (avoid `@`, `/`, `:`, `?`, `#` so URL-encoding never breaks `asyncpg`):
```bash
# Run locally or on EC2 to generate values for .env:
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
echo "API_KEY=la_live_$(openssl rand -hex 24)"
```

### Exact Connection String Formats

| Context | Format |
| :--- | :--- |
| **Container-to-Container (`backend-api` → `postgres` on EC2 / Local Docker)** | `postgresql+asyncpg://loan_app:<POSTGRES_PASSWORD>@postgres:5432/loan_approval` |
| **Local Host CLI (`alembic` / `psql` on laptop → Local Docker Postgres)** | `postgresql+asyncpg://loan_app:<POSTGRES_PASSWORD>@127.0.0.1:5432/loan_approval` |
| **Raw `psql` CLI (no `+asyncpg` driver prefix)** | `postgresql://loan_app:<POSTGRES_PASSWORD>@127.0.0.1:5432/loan_approval` |
| **Optional External Managed DB (AWS RDS / Supabase — requires SSL)** | `postgresql+asyncpg://<USER>:<PASS>@<HOST>:5432/<DB>?ssl=require` |

> **Important:**
> - Always use `postgresql+asyncpg://` for SQLAlchemy 2.0 Async + Alembic (when `alembic/env.py` uses `async_engine_from_config`).
> - Inside Docker Compose, the hostname is the service name **`postgres`**, NEVER `localhost` or `127.0.0.1`.

---

## 7. Production `.env` File (Place at `~/loan-approval/infra/.env` on EC2)

Restrict file permissions after creating it: `chmod 600 ~/loan-approval/infra/.env`.

```env
# === Deployment & Registry ===
ENVIRONMENT=production
AWS_REGION=ap-southeast-1
ECR_REGISTRY=241677373000.dkr.ecr.ap-southeast-1.amazonaws.com
IMAGE_TAG=latest

# === Model Registry (S3 via EC2 IAM Role) ===
ARTIFACT_SOURCE=s3
S3_BUCKET=loan-approval-ml-2store-artifacts
MODEL_VERSION=v1.0.0
MODEL_CACHE_DIR=/tmp/model_cache
VERIFY_CHECKSUM=true

# === Internal Service Wiring ===
ML_SERVICE_URL=http://ml-service:8001
ML_TIMEOUT_CONNECT=2.0
ML_TIMEOUT_READ=5.0

# === API Security & Underwriting Policy ===
API_KEY=<GENERATED_API_KEY>
APPROVAL_THRESHOLD=0.60
MANUAL_REVIEW_LOW=0.45
MAX_BATCH_SIZE=500

# === PostgreSQL (Docker Internal) ===
POSTGRES_USER=loan_app
POSTGRES_PASSWORD=<GENERATED_POSTGRES_PASSWORD>
POSTGRES_DB=loan_approval
DATABASE_URL=postgresql+asyncpg://loan_app:<GENERATED_POSTGRES_PASSWORD>@postgres:5432/loan_approval

# === Logging ===
LOG_LEVEL=INFO
```
- [ ] `~/loan-approval/infra/.env` created on EC2 with `chmod 600`

---

## 8. Domain & HTTPS Setup (Optional but Recommended)
If you have a domain/subdomain (e.g., `api.yourdomain.com`):
1. Create a DNS **A Record**: `api.yourdomain.com` → `<EC2_ELASTIC_IP>` (TTL 300s).
2. On EC2, issue a free Let's Encrypt certificate (stop Nginx briefly for standalone challenge, or use webroot):
```bash
sudo apt-get install -y certbot
sudo certbot certonly --standalone -d api.yourdomain.com --agree-tos -m <your-email> --non-interactive
```
3. Uncomment the `443 ssl` server block in `infra/nginx/nginx.conf`, set `server_name api.yourdomain.com;`, and mount `/etc/letsencrypt:/etc/letsencrypt:ro`.

*If you do not have a domain yet*, Nginx serves cleanly over `http://<EC2_ELASTIC_IP>` for Postman testing.

---

## 9. GitHub Repository Secrets (For `.github/workflows/ci-cd.yml`)
Go to **GitHub Repo → Settings → Secrets and variables → Actions → New repository secret**:

| Secret Name | Value |
| :--- | :--- |
| `AWS_REGION` | `ap-southeast-1` |
| `AWS_ACCESS_KEY_ID` | IAM deploy user key (ECR push permission only) |
| `AWS_SECRET_ACCESS_KEY` | IAM deploy user secret |
| `ECR_REGISTRY` | `241677373000.dkr.ecr.ap-southeast-1.amazonaws.com` |
| `EC2_HOST` | `<EC2_ELASTIC_IP>` |
| `EC2_USER` | `ubuntu` |
| `EC2_SSH_KEY` | Full contents of `loan-approval.pem` |

> Create a dedicated IAM user (`github-ecr-pusher`) with **only** `AmazonEC2ContainerRegistryPowerUser` for CI/CD—never reuse your root account keys.

---

## 10. Postman Environment Values
Import `postman/loan_approval.collection.json` and `postman/ec2.environment.json`, then fill in:

| Variable | Value |
| :--- | :--- |
| `base_url` | `https://api.yourdomain.com` *(or `http://<EC2_ELASTIC_IP>`)* |
| `api_key` | Same `<GENERATED_API_KEY>` from EC2 `.env` |

---

## 11. Go-Live & Verification Commands (Run After Deploy)

### 1. First Deploy on EC2
```bash
cd ~/loan-approval/infra
aws ecr get-login-password --region ap-southeast-1 | docker login --username AWS --password-stdin 241677373000.dkr.ecr.ap-southeast-1.amazonaws.com
docker compose pull
docker compose up -d
docker compose ps
```

### 2. Verify Health & End-to-End Prediction (From Your Laptop)
```bash
# Public health check (must show db: ok, ml_service: ok, model_version: v1.0.0)
curl -s http://<EC2_ELASTIC_IP>/health | jq

# Authenticated smoke test (matches notebook sample applicant)
curl -s -X POST http://<EC2_ELASTIC_IP>/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <GENERATED_API_KEY>" \
  -d '{
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000
  }' | jq
```

### 3. Security & Audit Verification
- [ ] `curl -m 3 http://<EC2_ELASTIC_IP>:8000/health` times out (backend port closed externally)
- [ ] `curl -m 3 http://<EC2_ELASTIC_IP>:8001/internal/ready` times out (ML port closed externally)
- [ ] Missing `X-API-Key` returns `401 Unauthorized`
- [ ] `cibil_score: 1200` returns `422 Unprocessable Entity`
- [ ] `GET /api/v1/predictions/<prediction_id>` returns the logged row from PostgreSQL
- [ ] `GET /api/v1/analytics/summary` returns live aggregate stats
- [ ] `docker stats --no-stream` on EC2 shows comfortable RAM/CPU headroom