"""Standalone FastAPI web app and inference service for the Loan Approval Stacking model.

Serves the Warm Magazine Cream editorial web UI at GET / (from ./static) alongside
all four trained pipelines (Stacking Meta-Classifier + Random Forest + Gradient Boosting
+ Decision Tree) with a lean memory footprint suitable for 1 GiB RAM AWS Free Tier EC2.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger("loan_approval_api")

DECISION_THRESHOLD = 0.50
CATEGORICAL_COLS = frozenset({"education", "self_employed"})
ASSET_COLS: tuple[str, ...] = (
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
)
ASSET_PRETTY_NAMES: dict[str, str] = {
    "residential_assets_value": "Residential Assets",
    "commercial_assets_value": "Commercial Assets",
    "luxury_assets_value": "Luxury Assets",
    "bank_asset_value": "Bank Assets",
}

STATIC_DIR = Path(__file__).resolve().parent / "static"

RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "60"))
RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))

BASE_MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "random_forest",
        "filename": "random_forest_pipeline.joblib",
        "name": "Random Forest (tuned)",
        "csv_key": "Random Forest (tuned)",
        "default_weight": 4.696,
        "default_metrics": {
            "cv_f1": 0.9763,
            "test_accuracy": 0.9789,
            "test_roc_auc": 0.9984,
        },
    },
    {
        "id": "gradient_boosting",
        "filename": "gradient_boosting_pipeline.joblib",
        "name": "Gradient Boosting (tuned)",
        "csv_key": "Gradient Boosting (tuned)",
        "default_weight": 3.094,
        "default_metrics": {
            "cv_f1": 0.9815,
            "test_accuracy": 0.9824,
            "test_roc_auc": 0.9985,
        },
    },
    {
        "id": "decision_tree",
        "filename": "decision_tree_pipeline.joblib",
        "name": "Decision Tree (tuned)",
        "csv_key": "Decision Tree (tuned)",
        "default_weight": 2.043,
        "default_metrics": {
            "cv_f1": 0.9809,
            "test_accuracy": 0.9813,
            "test_roc_auc": 0.9913,
        },
    },
)

CURRENCY_CONFIG: dict[str, Any] = {
    "primary": "INR",
    "symbol": "\u20b9",
    "secondary": "USD",
    "usd_rate": 85.0,
    "rate_note": "Approximate conversion at 1 USD = 85 INR",
}

FEATURE_RANGES: dict[str, dict[str, Any]] = {
    "cibil_score": {
        "min": 300,
        "max": 900,
        "median": 600,
        "step": 1,
        "unit": "score",
        "nullable": False,
        "hard_min": 300,
        "hard_max": 900,
        "hint": "Credit bureau score from 300 to 900. Scores at or above 550 strongly favor approval.",
    },
    "loan_term": {
        "min": 2,
        "max": 20,
        "median": 10,
        "step": 1,
        "unit": "years",
        "nullable": False,
        "hard_min": 1,
        "hard_max": 40,
        "hint": "Dataset range is 2 to 20 years (API accepts 1 to 40). Short 2 to 4 year terms can rescue lower CIBIL scores.",
    },
    "no_of_dependents": {
        "min": 0,
        "max": 5,
        "median": 3,
        "step": 1,
        "unit": "dependents",
        "nullable": False,
        "hard_min": 0,
        "hard_max": 20,
        "hint": "Dataset range is 0 to 5 dependents (API accepts 0 to 20).",
    },
    "income_annum": {
        "min": 200000,
        "max": 9900000,
        "median": 5100000,
        "step": 100000,
        "unit": "INR",
        "nullable": False,
        "hard_min": 1,
        "hard_max": None,
        "hint": "Annual income in INR (dataset range: 200,000 to 9,900,000).",
    },
    "loan_amount": {
        "min": 300000,
        "max": 39500000,
        "median": 14500000,
        "step": 100000,
        "unit": "INR",
        "nullable": False,
        "hard_min": 1,
        "hard_max": None,
        "hint": "Requested loan principal in INR (dataset range: 300,000 to 39,500,000).",
    },
    "residential_assets_value": {
        "min": 0,
        "max": 29100000,
        "median": 5600000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional residential property value in INR. Leave blank to test server median imputation.",
    },
    "commercial_assets_value": {
        "min": 0,
        "max": 19400000,
        "median": 3700000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional commercial property value in INR. Leave blank to test server median imputation.",
    },
    "luxury_assets_value": {
        "min": 0,
        "max": 39200000,
        "median": 14600000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional luxury asset value in INR. Leave blank to test server median imputation.",
    },
    "bank_asset_value": {
        "min": 0,
        "max": 14700000,
        "median": 4600000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional bank deposits and liquid savings in INR. Leave blank to test server median imputation.",
    },
}

VERIFIED_PRESETS: list[dict[str, Any]] = [
    {
        "id": "strong_approval",
        "label": "Strong Approval: High CIBIL 778, 12 yr",
        "description": "High credit score well above the 550 cliff with unanimous 3 of 3 tree approval.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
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
            "bank_asset_value": 8000000,
        },
    },
    {
        "id": "clear_rejection",
        "label": "Clear Rejection: Low CIBIL 420, 14 yr",
        "description": "Low credit score combined with a 14 year term leads to unanimous 3 of 3 rejection.",
        "expected_outcome": "Rejected",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 3,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 4100000,
            "loan_amount": 16200000,
            "loan_term": 14,
            "cibil_score": 420,
            "residential_assets_value": 1200000,
            "commercial_assets_value": 500000,
            "luxury_assets_value": 4500000,
            "bank_asset_value": 900000,
        },
    },
    {
        "id": "short_term_rescue",
        "label": "Short-Term Rescue: Low CIBIL 483, 4 yr",
        "description": "CIBIL sits below 550, yet a compact 4 year term flips all 3 models to Approved. Slide term to 14 years to watch it flip.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 3,
            "education": "Not Graduate",
            "self_employed": "No",
            "income_annum": 6400000,
            "loan_amount": 24400000,
            "loan_term": 4,
            "cibil_score": 483,
            "residential_assets_value": 7800000,
            "commercial_assets_value": 2400000,
            "luxury_assets_value": 19100000,
            "bank_asset_value": 4500000,
        },
    },
    {
        "id": "borderline_split",
        "label": "Borderline Split Vote: CIBIL 483, Modest Income",
        "description": "Genuine base-model disagreement near 50%: Gradient Boosting approves while Random Forest and Decision Tree reject.",
        "expected_outcome": "Rejected",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 5,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 400000,
            "loan_amount": 1400000,
            "loan_term": 4,
            "cibil_score": 483,
            "residential_assets_value": 1100000,
            "commercial_assets_value": 700000,
            "luxury_assets_value": 800000,
            "bank_asset_value": 100000,
        },
    },
    {
        "id": "high_income_low_credit",
        "label": "High Income, Low Credit: CIBIL 380, 16 yr",
        "description": "Top-tier annual income (9.6M INR) and large collateral still cannot beat a 380 CIBIL score on a 16 year term.",
        "expected_outcome": "Rejected",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 1,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 9600000,
            "loan_amount": 28000000,
            "loan_term": 16,
            "cibil_score": 380,
            "residential_assets_value": 18500000,
            "commercial_assets_value": 12000000,
            "luxury_assets_value": 25000000,
            "bank_asset_value": 11000000,
        },
    },
    {
        "id": "education_parity",
        "label": "Education Parity Check: Not Graduate, Self-Employed",
        "description": "Identical finances and CIBIL 778 as Strong Approval, proving education and self-employment barely change the score.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 2,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 9600000,
            "loan_amount": 29900000,
            "loan_term": 12,
            "cibil_score": 778,
            "residential_assets_value": 2400000,
            "commercial_assets_value": 17600000,
            "luxury_assets_value": 22700000,
            "bank_asset_value": 8000000,
        },
    },
    {
        "id": "missing_assets",
        "label": "Missing Assets Imputation: All 4 Assets Blank",
        "description": "All four collateral values are null, demonstrating automatic median imputation inside the scikit-learn pipeline.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 6200000,
            "loan_amount": 18500000,
            "loan_term": 10,
            "cibil_score": 720,
            "residential_assets_value": None,
            "commercial_assets_value": None,
            "luxury_assets_value": None,
            "bank_asset_value": None,
        },
    },
    {
        "id": "invalid_demo",
        "label": "Invalid Input Error Demo: Triggers HTTP 422",
        "description": "Intentionally out-of-range values (CIBIL 999, negative income, 60 year term) to demonstrate live validation and 422 handling.",
        "expected_outcome": "Validation Error (422)",
        "expect_validation_error": True,
        "payload": {
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": -50000,
            "loan_amount": 15000000,
            "loan_term": 60,
            "cibil_score": 999,
            "residential_assets_value": 5000000,
            "commercial_assets_value": 2000000,
            "luxury_assets_value": 8000000,
            "bank_asset_value": 3000000,
        },
    },
]


class SlidingWindowRateLimiter:
    """Lightweight thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            # Periodic cleanup to keep memory tiny on 1 GiB RAM instances
            if len(self._hits) > 1000:
                stale_keys = [
                    k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff
                ]
                for k in stale_keys:
                    del self._hits[k]

            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(math.ceil(bucket[0] + self.window_seconds - now)))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def resolve_model_dir() -> Path:
    """Locate the exported model directory (MODEL_DIR env -> ./model -> ../model)."""
    here = Path(__file__).resolve().parent
    env_dir = os.getenv("MODEL_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        here / "model",
        here.parent / "model",
    ]
    for candidate in candidates:
        if candidate and (candidate / "loan_pipeline.joblib").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find 'loan_pipeline.joblib'. Set MODEL_DIR or place the 'model/' folder "
        "next to app.py (or one level up in 2submit/model/)."
    )


def load_model_comparison(model_dir: Path) -> dict[str, dict[str, float]]:
    """Read per-model CV F1, test accuracy, and test ROC-AUC from model_comparison.csv if present."""
    csv_path = model_dir / "model_comparison.csv"
    parsed: dict[str, dict[str, float]] = {}
    if not csv_path.is_file():
        return parsed
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                model_label = (row.get("") or "").strip()
                if not model_label:
                    continue
                parsed[model_label] = {
                    "cv_f1": round(float(row["CV F1"]), 4),
                    "test_accuracy": round(float(row["Accuracy"]), 4),
                    "test_roc_auc": round(float(row["ROC-AUC"]), 4),
                }
    except Exception as exc:
        logger.warning("Could not parse model_comparison.csv (%s); using default metrics.", exc)
    return parsed


def extract_meta_weights(stacking_pipeline: Any) -> dict[str, float]:
    """Extract meta-classifier LogisticRegression coefficients for each base model."""
    weights: dict[str, float] = {
        spec["id"]: spec["default_weight"] for spec in BASE_MODEL_SPECS
    }
    try:
        clf = stacking_pipeline.named_steps.get("classifier") or stacking_pipeline.steps[-1][1]
        estimator_names = [name for name, _ in clf.estimators]
        coefs = clf.final_estimator_.coef_[0]
        for name, coef in zip(estimator_names, coefs):
            if name in weights:
                weights[name] = round(float(coef), 3)
    except Exception as exc:
        logger.warning("Using default meta-classifier weights (%s).", exc)
    return weights


class LoanApplication(BaseModel):
    """Single retail loan application payload with strict domain validation."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
                "bank_asset_value": 8000000,
            }
        }
    )

    no_of_dependents: int = Field(..., ge=0, le=20, description="Number of dependents (0 to 20)")
    education: Literal["Graduate", "Not Graduate"] = Field(..., description="Graduate or Not Graduate")
    self_employed: Literal["Yes", "No"] = Field(..., description="Yes or No")
    income_annum: float = Field(..., gt=0, description="Annual income in INR (must be > 0)")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in INR (must be > 0)")
    loan_term: int = Field(..., ge=1, le=40, description="Loan duration in years (1 to 40)")
    cibil_score: int = Field(..., ge=300, le=900, description="Credit bureau score (300 to 900)")
    residential_assets_value: float | None = Field(
        default=None, ge=0, description="Residential asset value in INR (>= 0, nullable)"
    )
    commercial_assets_value: float | None = Field(
        default=None, ge=0, description="Commercial asset value in INR (>= 0, nullable)"
    )
    luxury_assets_value: float | None = Field(
        default=None, ge=0, description="Luxury asset value in INR (>= 0, nullable)"
    )
    bank_asset_value: float | None = Field(
        default=None, ge=0, description="Bank asset value in INR (>= 0, nullable)"
    )

    @field_validator("education", "self_employed", mode="before")
    @classmethod
    def strip_strings(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class BatchLoanRequest(BaseModel):
    """Batch request containing 1 to 200 loan applications."""

    applications: list[LoanApplication] = Field(..., min_length=1, max_length=200)


class PredictionResponse(BaseModel):
    prediction: Literal["Approved", "Rejected"]
    approval_probability: float
    confidence_band: Literal["High Confidence", "Moderate Confidence", "Borderline"]
    threshold: float
    model_name: str
    inference_ms: float


class BatchPredictionResponse(BaseModel):
    count: int
    approved_count: int
    rejected_count: int
    threshold: float
    model_name: str
    inference_ms: float
    results: list[PredictionResponse]


class CommitteeConsensus(BaseModel):
    approved_votes: int
    rejected_votes: int
    total_voters: int
    summary: str


class BaseModelVote(BaseModel):
    id: str
    name: str
    meta_weight: float
    prediction: Literal["Approved", "Rejected"]
    approval_probability: float
    cv_f1: float
    test_accuracy: float
    test_roc_auc: float


class DriverBullet(BaseModel):
    tag: str
    tone: Literal["positive", "negative", "neutral", "warning"]
    text: str


class CommitteePredictionResponse(BaseModel):
    prediction: Literal["Approved", "Rejected"]
    approval_probability: float
    confidence_band: Literal["High Confidence", "Moderate Confidence", "Borderline"]
    threshold: float
    model_name: str
    inference_ms: float
    consensus: CommitteeConsensus
    committee: list[BaseModelVote]
    drivers: list[DriverBullet]
    imputed_fields: list[str]


def build_feature_df(records: list[dict[str, Any]], feature_order: list[str]) -> pd.DataFrame:
    """Order columns strictly to feature_order with safe NaN handling for SimpleImputer."""
    cols: dict[str, pd.Series] = {}
    for col in feature_order:
        vals = [np.nan if rec.get(col) is None else rec.get(col) for rec in records]
        if col in CATEGORICAL_COLS:
            cols[col] = pd.Series(vals, dtype=object)
        else:
            cols[col] = pd.to_numeric(pd.Series(vals, dtype=float), errors="coerce")
    return pd.DataFrame(cols, columns=feature_order)


def confidence_band(prob: float) -> Literal["High Confidence", "Moderate Confidence", "Borderline"]:
    margin = abs(prob - DECISION_THRESHOLD)
    if margin >= 0.35:
        return "High Confidence"
    if margin >= 0.15:
        return "Moderate Confidence"
    return "Borderline"


def build_drivers(
    application: LoanApplication,
    imputed_fields: list[str],
) -> list[DriverBullet]:
    """Generate 3 to 4 plain-English feature driver explanations for freshmen and reviewers."""
    bullets: list[DriverBullet] = []
    cibil = application.cibil_score
    term = application.loan_term
    lti = application.loan_amount / application.income_annum

    # 1. CIBIL score vs 550 cliff
    if cibil >= 700:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="positive",
                text=(
                    f"CIBIL {cibil} sits well above the 550 credit cliff, "
                    "which is the strongest positive signal in this dataset."
                ),
            )
        )
    elif cibil >= 550:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="positive",
                text=(
                    f"CIBIL {cibil} clears the 550 credit cliff, "
                    "providing a strong baseline toward approval."
                ),
            )
        )
    elif cibil >= 500:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="warning",
                text=(
                    f"CIBIL {cibil} sits just below the 550 credit cliff, "
                    "making loan term and repayment size decisive."
                ),
            )
        )
    else:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="negative",
                text=(
                    f"CIBIL {cibil} is well below the 550 credit cliff; "
                    "only a short 2 to 4 year term typically rescues approval."
                ),
            )
        )

    # 2. Loan term vs 2 to 4 year short-term rescue window
    if term <= 4:
        if cibil < 550:
            term_text = (
                f"Short {term} year loan term falls inside the 2 to 4 year window "
                "that can rescue applicants below CIBIL 550."
            )
        else:
            term_text = (
                f"Short {term} year repayment window lowers lender risk "
                "and reinforces the strong credit profile."
            )
        bullets.append(DriverBullet(tag="LOAN TERM", tone="positive", text=term_text))
    elif term <= 12:
        bullets.append(
            DriverBullet(
                tag="LOAN TERM",
                tone="neutral",
                text=(
                    f"Standard {term} year repayment term sits near the dataset median "
                    "(2 to 20 year range)."
                ),
            )
        )
    else:
        term_tone: Literal["warning", "negative"] = "negative" if cibil < 550 else "warning"
        bullets.append(
            DriverBullet(
                tag="LOAN TERM",
                tone=term_tone,
                text=(
                    f"Long {term} year repayment horizon adds exposure and provides "
                    "no short-term rescue below the 550 CIBIL cliff."
                ),
            )
        )

    # 3. Loan-to-Income ratio
    if lti <= 2.5:
        bullets.append(
            DriverBullet(
                tag="LOAN TO INCOME",
                tone="positive",
                text=(
                    f"Loan-to-income ratio of {lti:.2f}x is conservative compared "
                    "with the typical dataset ratio (~2.8x median)."
                ),
            )
        )
    elif lti <= 3.8:
        bullets.append(
            DriverBullet(
                tag="LOAN TO INCOME",
                tone="neutral",
                text=(
                    f"Loan-to-income ratio of {lti:.2f}x is within the normal dataset "
                    "band (typically 2.0x to 4.0x)."
                ),
            )
        )
    else:
        bullets.append(
            DriverBullet(
                tag="LOAN TO INCOME",
                tone="warning",
                text=(
                    f"Loan-to-income ratio of {lti:.2f}x is elevated, adding repayment "
                    "pressure on borderline credit profiles."
                ),
            )
        )

    # 4. Imputed asset fields (when any optional collateral asset is omitted / null)
    if imputed_fields:
        pretty = ", ".join(ASSET_PRETTY_NAMES.get(col, col) for col in imputed_fields)
        bullets.append(
            DriverBullet(
                tag="IMPUTED ASSETS",
                tone="neutral",
                text=(
                    f"{len(imputed_fields)} of 4 optional asset fields ({pretty}) were left blank "
                    "and auto-filled with training medians by SimpleImputer."
                ),
            )
        )

    return bullets


def build_consensus_summary(approved_votes: int, rejected_votes: int) -> str:
    total = approved_votes + rejected_votes
    if total == 0:
        return "Stacking meta-classifier active (base models unavailable)"
    if approved_votes == total:
        return f"Unanimous: all {total} base tree models vote Approved"
    if rejected_votes == total:
        return f"Unanimous: all {total} base tree models vote Rejected"
    return (
        f"Split vote: {approved_votes} Approved, {rejected_votes} Rejected "
        "(meta-classifier weighs the decision)"
    )


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@asynccontextmanager
async def lifespan(application: FastAPI):
    model_dir = resolve_model_dir()
    pipeline = joblib.load(model_dir / "loan_pipeline.joblib")
    feature_order: list[str] = json.loads(
        (model_dir / "feature_order.json").read_text(encoding="utf-8")
    )
    metrics: dict[str, Any] = json.loads(
        (model_dir / "metrics.json").read_text(encoding="utf-8")
    )
    comparison_metrics = load_model_comparison(model_dir)
    meta_weights = extract_meta_weights(pipeline)

    # Warm-up row used once at startup so the first live request is fast
    warmup_row = build_feature_df(
        [
            {
                "no_of_dependents": 2,
                "education": "Graduate",
                "self_employed": "No",
                "income_annum": 5000000,
                "loan_amount": 15000000,
                "loan_term": 12,
                "cibil_score": 700,
                "residential_assets_value": 5000000,
                "commercial_assets_value": 2000000,
                "luxury_assets_value": 8000000,
                "bank_asset_value": 3000000,
            }
        ],
        feature_order,
    )
    pipeline.predict_proba(warmup_row)

    # Load optional base models gracefully (all 3 exist in 2submit/model/)
    committee_models: list[dict[str, Any]] = []
    models_loaded: list[str] = ["stacking"]

    for spec in BASE_MODEL_SPECS:
        model_path = model_dir / spec["filename"]
        if not model_path.is_file():
            logger.warning("Optional base model '%s' not found at %s; skipping.", spec["id"], model_path)
            continue
        try:
            base_pipe = joblib.load(model_path)
            base_pipe.predict_proba(warmup_row)
            csv_stats = comparison_metrics.get(spec["csv_key"], spec["default_metrics"])
            committee_models.append(
                {
                    "id": spec["id"],
                    "name": spec["name"],
                    "meta_weight": meta_weights.get(spec["id"], spec["default_weight"]),
                    "pipeline": base_pipe,
                    "cv_f1": csv_stats["cv_f1"],
                    "test_accuracy": csv_stats["test_accuracy"],
                    "test_roc_auc": csv_stats["test_roc_auc"],
                }
            )
            models_loaded.append(spec["id"])
        except Exception as exc:
            logger.warning("Failed to load base model '%s': %s", spec["id"], exc)

    application.state.model_dir = str(model_dir)
    application.state.pipeline = pipeline
    application.state.committee_models = committee_models
    application.state.models_loaded = models_loaded
    application.state.feature_order = feature_order
    application.state.metrics = metrics
    application.state.model_name = metrics.get("model", "Stacking Meta-Classifier")
    application.state.rate_limiter.reset()
    yield


app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "FastAPI web app and inference service serving the 50/50 balanced Stacking "
        "Meta-Classifier (Decision Tree + Gradient Boosting + Random Forest -> Logistic Regression)."
    ),
    version="1.2.0",
    lifespan=lifespan,
)

app.state.rate_limiter = SlidingWindowRateLimiter(
    max_requests=RATE_LIMIT_MAX_REQUESTS,
    window_seconds=RATE_LIMIT_WINDOW_SECONDS,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limit_predict_middleware(request: Request, call_next):
    """Apply lightweight per-IP rate limiting to POST /predict* endpoints."""
    if request.method == "POST" and request.url.path.startswith("/predict"):
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        allowed, retry_after = limiter.check(get_client_ip(request))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please wait a few seconds and try again."
                },
                headers={"Retry-After": str(retry_after)},
            )
    return await call_next(request)


app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR), check_dir=False),
    name="static",
)


@app.get("/", include_in_schema=False)
def root():
    index_file = STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file, media_type="text/html")
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def health() -> dict[str, Any]:
    """Liveness and model-readiness check."""
    loaded = hasattr(app.state, "pipeline") and app.state.pipeline is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": app.state.model_name,
        "training_strategy": app.state.metrics.get(
            "training_strategy", "random_undersampling_50_50"
        ),
        "models_loaded": list(getattr(app.state, "models_loaded", ["stacking"])),
    }


@app.get("/model-info", tags=["System"])
def model_info() -> dict[str, Any]:
    """Return model metadata, canonical input features, and held-out test metrics."""
    if not hasattr(app.state, "pipeline"):
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_name": app.state.model_name,
        "training_strategy": app.state.metrics.get(
            "training_strategy", "random_undersampling_50_50"
        ),
        "decision_threshold": DECISION_THRESHOLD,
        "feature_count": len(app.state.feature_order),
        "feature_order": app.state.feature_order,
        "metrics": {
            k: v
            for k, v in app.state.metrics.items()
            if k not in ("model", "training_strategy")
        },
    }


@app.get("/api/config", tags=["Web App"])
def api_config() -> dict[str, Any]:
    """Return currency rates, dataset statistics, input ranges, and 8 verified presets."""
    if not hasattr(app.state, "pipeline"):
        raise HTTPException(status_code=503, detail="Model not loaded")
    metrics = app.state.metrics
    return {
        "currency": CURRENCY_CONFIG,
        "threshold": DECISION_THRESHOLD,
        "dataset_stats": {
            "rows": 4269,
            "features": len(app.state.feature_order),
            "test_rows": 854,
            "test_accuracy": float(metrics.get("accuracy", 0.9813)),
            "test_roc_auc": float(metrics.get("roc_auc", 0.9987)),
            "test_pr_auc": float(metrics.get("pr_auc", 0.9992)),
        },
        "ranges": FEATURE_RANGES,
        "presets": VERIFIED_PRESETS,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(application: LoanApplication) -> PredictionResponse:
    """Score a single loan application (synchronous so scikit-learn runs in Starlette's threadpool)."""
    if not hasattr(app.state, "pipeline"):
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()
    df = build_feature_df([application.model_dump()], app.state.feature_order)
    prob = float(app.state.pipeline.predict_proba(df)[0, 1])
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return PredictionResponse(
        prediction="Approved" if prob >= DECISION_THRESHOLD else "Rejected",
        approval_probability=round(prob, 4),
        confidence_band=confidence_band(prob),
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
    )


@app.post("/predict/committee", response_model=CommitteePredictionResponse, tags=["Inference"])
def predict_committee(application: LoanApplication) -> CommitteePredictionResponse:
    """Score an application across the Stacking Meta-Classifier and all 3 base tree models."""
    if not hasattr(app.state, "pipeline"):
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()
    record = application.model_dump()
    df = build_feature_df([record], app.state.feature_order)

    meta_prob = float(app.state.pipeline.predict_proba(df)[0, 1])
    meta_pred: Literal["Approved", "Rejected"] = (
        "Approved" if meta_prob >= DECISION_THRESHOLD else "Rejected"
    )

    votes: list[BaseModelVote] = []
    for entry in getattr(app.state, "committee_models", []):
        base_prob = float(entry["pipeline"].predict_proba(df)[0, 1])
        base_pred: Literal["Approved", "Rejected"] = (
            "Approved" if base_prob >= DECISION_THRESHOLD else "Rejected"
        )
        votes.append(
            BaseModelVote(
                id=entry["id"],
                name=entry["name"],
                meta_weight=entry["meta_weight"],
                prediction=base_pred,
                approval_probability=round(base_prob, 4),
                cv_f1=entry["cv_f1"],
                test_accuracy=entry["test_accuracy"],
                test_roc_auc=entry["test_roc_auc"],
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    approved_votes = sum(1 for v in votes if v.prediction == "Approved")
    rejected_votes = len(votes) - approved_votes
    imputed_fields = [col for col in ASSET_COLS if record.get(col) is None]

    return CommitteePredictionResponse(
        prediction=meta_pred,
        approval_probability=round(meta_prob, 4),
        confidence_band=confidence_band(meta_prob),
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
        consensus=CommitteeConsensus(
            approved_votes=approved_votes,
            rejected_votes=rejected_votes,
            total_voters=len(votes),
            summary=build_consensus_summary(approved_votes, rejected_votes),
        ),
        committee=votes,
        drivers=build_drivers(application, imputed_fields),
        imputed_fields=imputed_fields,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchLoanRequest) -> BatchPredictionResponse:
    """Score up to 200 loan applications in a single vectorized call."""
    if not hasattr(app.state, "pipeline"):
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()
    records = [item.model_dump() for item in payload.applications]
    df = build_feature_df(records, app.state.feature_order)
    probs = app.state.pipeline.predict_proba(df)[:, 1]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    per_item_ms = round(elapsed_ms / len(probs), 2)

    results = [
        PredictionResponse(
            prediction="Approved" if float(p) >= DECISION_THRESHOLD else "Rejected",
            approval_probability=round(float(p), 4),
            confidence_band=confidence_band(float(p)),
            threshold=DECISION_THRESHOLD,
            model_name=app.state.model_name,
            inference_ms=per_item_ms,
        )
        for p in probs
    ]
    approved = sum(1 for r in results if r.prediction == "Approved")
    return BatchPredictionResponse(
        count=len(results),
        approved_count=approved,
        rejected_count=len(results) - approved,
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
        results=results,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
