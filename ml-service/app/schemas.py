"""Pydantic v2 request and response schemas for the internal ML scoring API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ReadyResponse(BaseModel):
    """Readiness probe payload returned by GET /internal/ready."""

    status: str = "ready"
    model_version: str
    model_loaded: bool
    metrics: dict[str, Any]


class ScoreRequest(BaseModel):
    """Batch scoring request payload for POST /internal/score."""

    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)


class ScoreItem(BaseModel):
    """Individual application scoring result."""

    approval_probability: float


class ScoreResponse(BaseModel):
    """Batch scoring response payload from POST /internal/score."""

    model_version: str
    inference_ms: float
    scores: list[ScoreItem]
