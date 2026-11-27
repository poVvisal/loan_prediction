"""Repository layer for persisting and querying prediction logs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PredictionLog


def _compute_percentile_cont(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching PostgreSQL percentile_cont(q)."""
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lower_idx = math.floor(pos)
    upper_idx = math.ceil(pos)
    if lower_idx == upper_idx:
        return float(sorted_values[lower_idx])
    weight = pos - lower_idx
    return float(
        sorted_values[lower_idx] * (1.0 - weight)
        + sorted_values[upper_idx] * weight
    )


class PredictionRepository:
    """Data access methods for the prediction_logs audit table."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, log: PredictionLog) -> PredictionLog:
        """Persist a single prediction log entry."""
        self.session.add(log)
        await self.session.commit()
        await self.session.refresh(log)
        return log

    async def create_many(
        self, logs: Sequence[PredictionLog]
    ) -> list[PredictionLog]:
        """Persist a batch of prediction log entries atomically."""
        log_list = list(logs)
        self.session.add_all(log_list)
        await self.session.commit()
        return log_list

    async def get_by_id(self, prediction_id: UUID) -> PredictionLog | None:
        """Fetch a single prediction log by UUID."""
        stmt = select(PredictionLog).where(PredictionLog.id == prediction_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_analytics_summary(self) -> dict[str, Any]:
        """Compute aggregate volume, rates, mean CIBIL, and p95 latency."""
        conn = await self.session.connection()
        dialect_name = conn.dialect.name

        approved_expr = case(
            (PredictionLog.decision == "Approved", 1.0), else_=0.0
        )
        manual_review_expr = case(
            (PredictionLog.decision_tier == "Manual-Review", 1.0), else_=0.0
        )

        if dialect_name == "postgresql":
            stmt = select(
                func.count(PredictionLog.id).label("volume"),
                func.coalesce(func.avg(approved_expr), 0.0).label(
                    "approval_rate"
                ),
                func.coalesce(func.avg(manual_review_expr), 0.0).label(
                    "manual_review_rate"
                ),
                func.coalesce(func.avg(PredictionLog.cibil_score), 0.0).label(
                    "avg_cibil_score"
                ),
                func.coalesce(
                    func.percentile_cont(0.95).within_group(
                        PredictionLog.total_latency_ms
                    ),
                    0.0,
                ).label("p95_latency_ms"),
            )
            row = (await self.session.execute(stmt)).one()
            return {
                "volume": int(row.volume or 0),
                "approval_rate": round(float(row.approval_rate or 0.0), 4),
                "manual_review_rate": round(
                    float(row.manual_review_rate or 0.0), 4
                ),
                "avg_cibil_score": round(float(row.avg_cibil_score or 0.0), 2),
                "p95_latency_ms": round(float(row.p95_latency_ms or 0.0), 2),
            }

        # Fallback for SQLite (used in unit/integration tests)
        agg_stmt = select(
            func.count(PredictionLog.id).label("volume"),
            func.coalesce(func.avg(approved_expr), 0.0).label("approval_rate"),
            func.coalesce(func.avg(manual_review_expr), 0.0).label(
                "manual_review_rate"
            ),
            func.coalesce(func.avg(PredictionLog.cibil_score), 0.0).label(
                "avg_cibil_score"
            ),
        )
        row = (await self.session.execute(agg_stmt)).one()
        volume = int(row.volume or 0)

        p95_latency = 0.0
        if volume > 0:
            lat_stmt = select(PredictionLog.total_latency_ms).order_by(
                PredictionLog.total_latency_ms.asc()
            )
            latencies = [
                float(val)
                for val in (await self.session.execute(lat_stmt)).scalars().all()
            ]
            p95_latency = _compute_percentile_cont(latencies, 0.95)

        return {
            "volume": volume,
            "approval_rate": round(float(row.approval_rate or 0.0), 4),
            "manual_review_rate": round(
                float(row.manual_review_rate or 0.0), 4
            ),
            "avg_cibil_score": round(float(row.avg_cibil_score or 0.0), 2),
            "p95_latency_ms": round(p95_latency, 2),
        }
