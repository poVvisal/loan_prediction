"""Protected /api/v1 underwriting prediction, lookup, and analytics endpoints."""

from __future__ import annotations

import time
import uuid
from decimal import Decimal
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import (
    get_ml_client,
    get_prediction_repository,
    get_request_id,
    get_underwriting_service,
)
from app.core.security import verify_api_key
from app.db.models import PredictionLog
from app.db.repository import PredictionRepository
from app.schemas.loan import (
    AnalyticsSummaryResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    LoanApplicationRequest,
    PredictionDetailResponse,
    PredictionResponse,
)
from app.services.ml_client import MLServiceClient
from app.services.underwriting import UnderwritingService

router = APIRouter(
    prefix="/api/v1",
    tags=["predictions"],
    dependencies=[Depends(verify_api_key)],
)


def _to_prediction_response(log: PredictionLog) -> PredictionResponse:
    return PredictionResponse(
        prediction_id=log.id,
        request_id=log.request_id,
        model_version=log.model_version,
        decision=log.decision,
        decision_tier=log.decision_tier,
        approval_probability=log.approval_prob,
        threshold_used=log.threshold_used,
        loan_to_income=float(log.loan_to_income),
        inference_ms=log.inference_ms,
        total_latency_ms=log.total_latency_ms,
        created_at=log.created_at,
    )


def _to_prediction_detail_response(
    log: PredictionLog,
) -> PredictionDetailResponse:
    return PredictionDetailResponse(
        prediction_id=log.id,
        request_id=log.request_id,
        model_version=log.model_version,
        decision=log.decision,
        decision_tier=log.decision_tier,
        approval_probability=log.approval_prob,
        threshold_used=log.threshold_used,
        loan_to_income=float(log.loan_to_income),
        inference_ms=log.inference_ms,
        total_latency_ms=log.total_latency_ms,
        created_at=log.created_at,
        cibil_score=log.cibil_score,
        input_payload=log.input_payload,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict_single(
    payload: LoanApplicationRequest,
    request_id: Annotated[str, Depends(get_request_id)],
    ml_client: Annotated[MLServiceClient, Depends(get_ml_client)],
    underwriting: Annotated[
        UnderwritingService, Depends(get_underwriting_service)
    ],
    repo: Annotated[PredictionRepository, Depends(get_prediction_repository)],
) -> PredictionResponse:
    """Score a single loan application, apply underwriting policy, and persist."""
    started_at = time.perf_counter()
    ml_record = payload.to_ml_record()

    score_result = await ml_client.score(
        records=[ml_record],
        request_id=request_id,
    )
    probability = score_result.probabilities[0]
    decision = underwriting.evaluate(payload, probability)

    total_latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    log = PredictionLog(
        id=uuid.uuid4(),
        request_id=request_id,
        model_version=score_result.model_version,
        input_payload=ml_record,
        cibil_score=payload.cibil_score,
        loan_to_income=Decimal(f"{decision.loan_to_income:.2f}"),
        approval_prob=decision.approval_probability,
        threshold_used=decision.threshold_used,
        decision=decision.decision,
        decision_tier=decision.decision_tier,
        inference_ms=round(score_result.inference_ms, 2),
        total_latency_ms=total_latency_ms,
    )
    saved = await repo.create(log)
    return _to_prediction_response(saved)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    payload: BatchPredictionRequest,
    request_id: Annotated[str, Depends(get_request_id)],
    ml_client: Annotated[MLServiceClient, Depends(get_ml_client)],
    underwriting: Annotated[
        UnderwritingService, Depends(get_underwriting_service)
    ],
    repo: Annotated[PredictionRepository, Depends(get_prediction_repository)],
) -> BatchPredictionResponse:
    """Score a batch of up to 500 loan applications and persist audit logs."""
    started_at = time.perf_counter()
    records = [app.to_ml_record() for app in payload.applications]

    score_result = await ml_client.score(
        records=records,
        request_id=request_id,
    )

    total_latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    inference_ms = round(score_result.inference_ms, 2)

    logs: list[PredictionLog] = []
    for application, ml_record, probability in zip(
        payload.applications, records, score_result.probabilities, strict=True
    ):
        decision = underwriting.evaluate(application, probability)
        logs.append(
            PredictionLog(
                id=uuid.uuid4(),
                request_id=request_id,
                model_version=score_result.model_version,
                input_payload=ml_record,
                cibil_score=application.cibil_score,
                loan_to_income=Decimal(f"{decision.loan_to_income:.2f}"),
                approval_prob=decision.approval_probability,
                threshold_used=decision.threshold_used,
                decision=decision.decision,
                decision_tier=decision.decision_tier,
                inference_ms=inference_ms,
                total_latency_ms=total_latency_ms,
            )
        )

    saved_logs = await repo.create_many(logs)
    return BatchPredictionResponse(
        request_id=request_id,
        model_version=score_result.model_version,
        count=len(saved_logs),
        inference_ms=inference_ms,
        total_latency_ms=total_latency_ms,
        predictions=[_to_prediction_response(log) for log in saved_logs],
    )


@router.get(
    "/predictions/{prediction_id}",
    response_model=PredictionDetailResponse,
)
async def get_prediction(
    prediction_id: UUID,
    repo: Annotated[PredictionRepository, Depends(get_prediction_repository)],
) -> PredictionDetailResponse:
    """Retrieve a persisted prediction record by its UUID."""
    log = await repo.get_by_id(prediction_id)
    if log is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction {prediction_id} not found.",
        )
    return _to_prediction_detail_response(log)


@router.get("/analytics/summary", response_model=AnalyticsSummaryResponse)
async def get_analytics_summary(
    repo: Annotated[PredictionRepository, Depends(get_prediction_repository)],
) -> AnalyticsSummaryResponse:
    """Return aggregate underwriting volume, rates, CIBIL average, and p95 latency."""
    summary = await repo.get_analytics_summary()
    return AnalyticsSummaryResponse(**summary)
