"""Pydantic v2 schemas for loan underwriting requests, responses, and analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

FEATURE_ORDER: tuple[str, ...] = (
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
)


class LoanApplicationRequest(BaseModel):
    """Single loan application underwriting request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # Core required fields
    cibil_score: int = Field(..., ge=300, le=900)
    income_annum: float = Field(..., gt=0)
    loan_amount: float = Field(..., gt=0)
    loan_term: int = Field(..., ge=2, le=20)

    # Secondary optional/nullable fields (imputed downstream by SimpleImputer)
    no_of_dependents: int | None = Field(default=None, ge=0, le=20)
    education: Literal["Graduate", "Not Graduate"] | None = None
    self_employed: Literal["Yes", "No"] | None = None
    residential_assets_value: float | None = Field(default=None, ge=0)
    commercial_assets_value: float | None = Field(default=None, ge=0)
    luxury_assets_value: float | None = Field(default=None, ge=0)
    bank_asset_value: float | None = Field(default=None, ge=0)

    @field_validator("education", "self_employed", mode="before")
    @classmethod
    def _strip_literal_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value

    def to_ml_record(self) -> dict[str, Any]:
        """Return a dict containing all 11 ML feature keys in canonical order."""
        return {
            "no_of_dependents": self.no_of_dependents,
            "education": self.education,
            "self_employed": self.self_employed,
            "income_annum": self.income_annum,
            "loan_amount": self.loan_amount,
            "loan_term": self.loan_term,
            "cibil_score": self.cibil_score,
            "residential_assets_value": self.residential_assets_value,
            "commercial_assets_value": self.commercial_assets_value,
            "luxury_assets_value": self.luxury_assets_value,
            "bank_asset_value": self.bank_asset_value,
        }


class BatchPredictionRequest(BaseModel):
    """Batch underwriting request capped at 500 applications."""

    applications: list[LoanApplicationRequest] = Field(
        ..., min_length=1, max_length=500
    )


class PredictionResponse(BaseModel):
    """Single loan prediction decision response."""

    model_config = ConfigDict(from_attributes=True)

    prediction_id: UUID
    request_id: str
    model_version: str
    decision: str
    decision_tier: str
    approval_probability: float
    threshold_used: float
    loan_to_income: float
    inference_ms: float
    total_latency_ms: float
    created_at: datetime


class PredictionDetailResponse(PredictionResponse):
    """Detailed prediction record retrieved from the audit log."""

    cibil_score: int
    input_payload: dict[str, Any]


class BatchPredictionResponse(BaseModel):
    """Batch loan prediction response."""

    request_id: str
    model_version: str
    count: int
    inference_ms: float
    total_latency_ms: float
    predictions: list[PredictionResponse]


class AnalyticsSummaryResponse(BaseModel):
    """Aggregate analytics computed over persisted prediction logs."""

    volume: int
    approval_rate: float
    manual_review_rate: float
    avg_cibil_score: float
    p95_latency_ms: float


class HealthResponse(BaseModel):
    """Public service health status."""

    status: str
    database: str
    ml_service: str
    model_version: str | None = None
