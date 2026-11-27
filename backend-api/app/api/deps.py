"""FastAPI dependency providers for routes."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db.repository import PredictionRepository
from app.db.session import get_db
from app.services.ml_client import MLServiceClient
from app.services.underwriting import UnderwritingService


def get_settings_dep(request: Request) -> Settings:
    """Return Settings attached to application state."""
    app_settings = getattr(request.app.state, "settings", None)
    if isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


def get_ml_client(request: Request) -> MLServiceClient:
    """Return the shared MLServiceClient from application state."""
    return request.app.state.ml_client


def get_underwriting_service(
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> UnderwritingService:
    """Construct UnderwritingService from active threshold settings."""
    return UnderwritingService(
        approval_threshold=settings.APPROVAL_THRESHOLD,
        manual_review_low=settings.MANUAL_REVIEW_LOW,
    )


def get_prediction_repository(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PredictionRepository:
    """Provide a PredictionRepository scoped to the current request session."""
    return PredictionRepository(db)


def get_request_id(request: Request) -> str:
    """Return the X-Request-ID bound by RequestContextMiddleware."""
    return getattr(request.state, "request_id", str(uuid.uuid4()))
