"""Public health endpoint checking database and ML service readiness."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_ml_client, get_request_id
from app.db.session import get_db
from app.schemas.loan import HealthResponse
from app.services.ml_client import MLServiceClient

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        status.HTTP_200_OK: {"model": HealthResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse},
    },
)
async def health_check(
    db: Annotated[AsyncSession, Depends(get_db)],
    ml_client: Annotated[MLServiceClient, Depends(get_ml_client)],
    request_id: Annotated[str, Depends(get_request_id)],
) -> HealthResponse | JSONResponse:
    """Verify PostgreSQL connectivity and ML service readiness."""
    db_status = "ok"
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Database health check failed: %s",
            exc,
            extra={"request_id": request_id},
        )
        db_status = "unavailable"

    ml_status = "ok"
    model_version: str | None = None
    try:
        ready = await ml_client.check_ready(request_id=request_id)
        model_version = ready.model_version
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "ML service health check failed: %s",
            exc,
            extra={"request_id": request_id},
        )
        ml_status = "unavailable"

    is_healthy = db_status == "ok" and ml_status == "ok"
    payload = HealthResponse(
        status="ok" if is_healthy else "degraded",
        database=db_status,
        ml_service=ml_status,
        model_version=model_version,
    )
    if not is_healthy:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )
    return payload
