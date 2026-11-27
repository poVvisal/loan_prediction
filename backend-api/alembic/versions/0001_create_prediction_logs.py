"""Create prediction_logs table and indexes.

Revision ID: 0001_create_prediction_logs
Revises:
Create Date: 2026-11-25 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_create_prediction_logs"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "prediction_logs",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column(
            "input_payload",
            postgresql.JSONB(astext_type=sa.Text()).with_variant(
                sa.JSON(), "sqlite"
            ),
            nullable=False,
        ),
        sa.Column("cibil_score", sa.Integer(), nullable=False),
        sa.Column(
            "loan_to_income",
            sa.Numeric(precision=10, scale=2),
            nullable=False,
        ),
        sa.Column("approval_prob", sa.Float(), nullable=False),
        sa.Column("threshold_used", sa.Float(), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.Column("decision_tier", sa.String(length=24), nullable=False),
        sa.Column("inference_ms", sa.Float(), nullable=False),
        sa.Column("total_latency_ms", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        "ix_prediction_logs_created_at_desc",
        "prediction_logs",
        [sa.text("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_prediction_logs_model_version_decision_tier",
        "prediction_logs",
        ["model_version", "decision_tier"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_prediction_logs_model_version_decision_tier",
        table_name="prediction_logs",
    )
    op.drop_index(
        "ix_prediction_logs_created_at_desc",
        table_name="prediction_logs",
    )
    op.drop_table("prediction_logs")
