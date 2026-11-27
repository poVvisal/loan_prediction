"""FastAPI application for internal loan-approval model scoring."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from .config import Settings, get_settings
from .registry import LoadedModel, load_model
from .schemas import ReadyResponse, ScoreItem, ScoreRequest, ScoreResponse

CATEGORICAL_FEATURES: frozenset[str] = frozenset({"education", "self_employed"})

DEFAULT_WARMUP_VALUES: dict[str, Any] = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 5000000.0,
    "loan_amount": 15000000.0,
    "loan_term": 12,
    "cibil_score": 700,
    "residential_assets_value": 5000000.0,
    "commercial_assets_value": 2000000.0,
    "luxury_assets_value": 8000000.0,
    "bank_asset_value": 3000000.0,
}


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("ml_service")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


logger = _configure_logger()


def _log_json(level: int, event: str, **fields: Any) -> None:
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": logging.getLevelName(level),
        "service": "ml-service",
        "event": event,
        **fields,
    }
    logger.log(level, json.dumps(payload, default=str))


def build_feature_dataframe(
    records: list[dict[str, Any]],
    feature_order: list[str],
) -> pd.DataFrame:
    """Build a DataFrame strictly ordered by feature_order with safe null handling.

    Missing keys and explicit ``None`` values are normalized to ``np.nan`` while
    preserving ``object`` dtype for categorical columns and numeric ``float``
    dtype for numeric columns so scikit-learn ``SimpleImputer`` handles partial
    and all-null batches cleanly.
    """
    columns_data: dict[str, pd.Series] = {}
    for col in feature_order:
        raw_values = [record.get(col, None) for record in records]
        has_string = any(isinstance(value, str) for value in raw_values)
        cleaned = [np.nan if value is None else value for value in raw_values]

        if col in CATEGORICAL_FEATURES or has_string:
            columns_data[col] = pd.Series(cleaned, dtype=object)
        else:
            columns_data[col] = pd.to_numeric(
                pd.Series(cleaned, dtype=float), errors="coerce"
            )

    return pd.DataFrame(columns_data, columns=feature_order)


def _warmup_model(loaded_model: LoadedModel) -> float:
    """Run a single dummy predict_proba call at startup to warm up the pipeline."""
    warmup_record = {
        col: DEFAULT_WARMUP_VALUES.get(col, np.nan)
        for col in loaded_model.feature_order
    }
    warmup_df = build_feature_dataframe([warmup_record], loaded_model.feature_order)
    t0 = time.perf_counter()
    loaded_model.pipeline.predict_proba(warmup_df)
    return round((time.perf_counter() - t0) * 1000.0, 3)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the ML scoring FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        active_settings = settings if settings is not None else get_settings()
        application.state.settings = active_settings
        application.state.model = None
        application.state.model_loaded = False

        t0 = time.perf_counter()
        loaded_model = load_model(active_settings)
        warmup_ms = _warmup_model(loaded_model)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        application.state.model = loaded_model
        application.state.model_loaded = True

        _log_json(
            logging.INFO,
            "model_loaded",
            model_version=loaded_model.model_version,
            artifact_source=active_settings.artifact_source,
            verify_checksum=active_settings.verify_checksum,
            feature_count=len(loaded_model.feature_order),
            warmup_ms=warmup_ms,
            startup_ms=load_ms,
        )
        try:
            yield
        finally:
            application.state.model = None
            application.state.model_loaded = False

    application = FastAPI(
        title="Loan Approval ML Scoring Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming_id or str(uuid.uuid4())
        request.state.request_id = request_id

        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            _log_json(
                logging.ERROR,
                "request_failed",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                latency_ms=latency_ms,
                error=str(exc),
            )
            raise

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        response.headers["X-Request-ID"] = request_id

        loaded_model: LoadedModel | None = getattr(application.state, "model", None)
        _log_json(
            logging.INFO,
            "http_request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=latency_ms,
            model_version=loaded_model.model_version if loaded_model else None,
        )
        return response

    @application.get("/internal/ready", response_model=ReadyResponse)
    async def ready(request: Request) -> ReadyResponse:
        loaded_model: LoadedModel | None = getattr(request.app.state, "model", None)
        is_loaded: bool = bool(getattr(request.app.state, "model_loaded", False))
        if loaded_model is None or not is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        return ReadyResponse(
            status="ready",
            model_version=loaded_model.model_version,
            model_loaded=True,
            metrics=loaded_model.metrics,
        )

    @application.post("/internal/score", response_model=ScoreResponse)
    def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
        """Synchronous scoring endpoint executed in Starlette's worker threadpool."""
        loaded_model: LoadedModel | None = getattr(request.app.state, "model", None)
        is_loaded: bool = bool(getattr(request.app.state, "model_loaded", False))
        if loaded_model is None or not is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        t0 = time.perf_counter()
        feature_df = build_feature_dataframe(payload.records, loaded_model.feature_order)
        probabilities = loaded_model.pipeline.predict_proba(feature_df)[:, 1]
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ScoreResponse(
            model_version=loaded_model.model_version,
            inference_ms=inference_ms,
            scores=[
                ScoreItem(approval_probability=float(prob))
                for prob in probabilities
            ],
        )

    return application


app = create_app()
