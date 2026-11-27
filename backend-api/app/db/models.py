"""SQLAlchemy 2.0 ORM models for underwriting prediction audit logs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Index,
    Integer,
    Numeric,
    String,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class PredictionLog(Base):
    """Immutable audit log of every loan underwriting prediction."""

    __tablename__ = "prediction_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    input_payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON(), "sqlite"),
        nullable=False,
    )
    cibil_score: Mapped[int] = mapped_column(Integer, nullable=False)
    loan_to_income: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), nullable=False
    )
    approval_prob: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    decision_tier: Mapped[str] = mapped_column(String(24), nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )


Index(
    "ix_prediction_logs_created_at_desc",
    PredictionLog.created_at.desc(),
)
Index(
    "ix_prediction_logs_model_version_decision_tier",
    PredictionLog.model_version,
    PredictionLog.decision_tier,
)
