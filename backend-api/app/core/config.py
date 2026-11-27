"""Environment-driven application configuration (zero hardcoded secrets)."""

from __future__ import annotations

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://loan_user:change_me@postgres:5432/loan_approval",
        description="Async SQLAlchemy database connection URL.",
    )
    ML_SERVICE_URL: str = Field(
        default="http://ml-service:8001",
        description="Internal base URL of the ML inference service.",
    )
    API_KEY: str = Field(
        default="",
        description="Expected X-API-Key secret for /api/v1/* endpoints.",
    )
    APPROVAL_THRESHOLD: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Minimum probability for Auto-Approved decision.",
    )
    MANUAL_REVIEW_LOW: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Lower bound for Manual-Review tier.",
    )
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Application log level.",
    )

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Settings:
        if self.MANUAL_REVIEW_LOW > self.APPROVAL_THRESHOLD:
            raise ValueError(
                "MANUAL_REVIEW_LOW must be less than or equal to APPROVAL_THRESHOLD"
            )
        return self


def get_settings() -> Settings:
    """Return a fresh Settings instance populated from the current environment."""
    return Settings()
