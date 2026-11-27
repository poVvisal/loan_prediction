"""Environment-driven configuration for the ML scoring service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

ArtifactSource = Literal["local", "s3"]

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    raise ValueError(f"Invalid boolean environment value: {raw!r}")


def _parse_artifact_source(raw: str | None) -> ArtifactSource:
    normalized = (raw or "local").strip().lower()
    if normalized not in ("local", "s3"):
        raise ValueError(
            f"Invalid ARTIFACT_SOURCE={raw!r}. Expected 'local' or 's3'."
        )
    return normalized  # type: ignore[return-value]


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded exclusively from environment variables."""

    model_version: str = "v1.0.0"
    artifact_source: ArtifactSource = "local"
    local_artifact_dir: str = "/app/artifacts"
    s3_bucket: str | None = None
    aws_region: str = "us-east-1"
    model_cache_dir: str = "/tmp/model_cache"
    verify_checksum: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from current process environment variables."""
        raw_bucket = os.getenv("S3_BUCKET")
        s3_bucket = raw_bucket.strip() if raw_bucket and raw_bucket.strip() else None

        return cls(
            model_version=os.getenv("MODEL_VERSION", "v1.0.0").strip() or "v1.0.0",
            artifact_source=_parse_artifact_source(os.getenv("ARTIFACT_SOURCE", "local")),
            local_artifact_dir=os.getenv("LOCAL_ARTIFACT_DIR", "/app/artifacts").strip()
            or "/app/artifacts",
            s3_bucket=s3_bucket,
            aws_region=os.getenv("AWS_REGION", "us-east-1").strip() or "us-east-1",
            model_cache_dir=os.getenv("MODEL_CACHE_DIR", "/tmp/model_cache").strip()
            or "/tmp/model_cache",
            verify_checksum=_parse_bool(os.getenv("VERIFY_CHECKSUM"), default=True),
        )


def get_settings() -> Settings:
    """Return fresh Settings loaded from the environment."""
    return Settings.from_env()
