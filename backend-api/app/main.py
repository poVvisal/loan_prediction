"""FastAPI application factory and ASGI entrypoint for the backend API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api.routes import health, predictions
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.db.session import create_db_engine, create_session_factory
from app.services.ml_client import (
    MLServiceClient,
    MLServiceTimeoutError,
    MLServiceUnavailableError,
)


def create_app(
    *,
    settings: Settings | None = None,
    ml_client: MLServiceClient | None = None,
    engine: AsyncEngine | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_settings: Settings = application.state.settings

        owns_engine = engine is None
        db_engine = engine or create_db_engine(active_settings.DATABASE_URL)
        application.state.engine = db_engine
        application.state.session_factory = create_session_factory(db_engine)

        owns_ml_client = ml_client is None
        active_ml_client = ml_client or MLServiceClient(
            base_url=active_settings.ML_SERVICE_URL
        )
        application.state.ml_client = active_ml_client

        try:
            yield
        finally:
            if owns_ml_client:
                await active_ml_client.close()
            if owns_engine:
                await db_engine.dispose()

    application = FastAPI(
        title="Loan Approval Underwriting API",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Pre-bind settings and any injected dependencies for testability.
    application.state.settings = cfg
    if engine is not None:
        application.state.engine = engine
        application.state.session_factory = create_session_factory(engine)
    if ml_client is not None:
        application.state.ml_client = ml_client

    application.add_middleware(RequestContextMiddleware)

    @application.exception_handler(MLServiceTimeoutError)
    async def _handle_ml_timeout(
        request: Request, exc: MLServiceTimeoutError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={"detail": str(exc)},
        )

    @application.exception_handler(MLServiceUnavailableError)
    async def _handle_ml_unavailable(
        request: Request, exc: MLServiceUnavailableError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    application.include_router(health.router)
    application.include_router(predictions.router)

    return application


app = create_app()
