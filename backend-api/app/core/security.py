"""API key authentication dependency using constant-time comparison."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _resolve_settings(request: Request) -> Settings:
    app_settings = getattr(request.app.state, "settings", None)
    if isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


async def verify_api_key(
    request: Request,
    provided_key: Annotated[str | None, Security(api_key_header)] = None,
) -> str:
    """Validate X-API-Key header against configured API_KEY in constant time."""
    settings = _resolve_settings(request)
    expected_key = settings.API_KEY

    if (
        not expected_key
        or not provided_key
        or not secrets.compare_digest(provided_key, expected_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    return provided_key
