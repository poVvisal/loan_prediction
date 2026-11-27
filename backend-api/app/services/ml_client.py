"""Pooled async HTTP client for communicating with the internal ML service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_ML_TIMEOUT = httpx.Timeout(connect=2.0, read=5.0, write=2.0, pool=2.0)


class MLServiceTimeoutError(Exception):
    """Raised when the ML inference service does not respond within timeout."""


class MLServiceUnavailableError(Exception):
    """Raised when the ML inference service is unreachable or returns an error."""


@dataclass(frozen=True, slots=True)
class MLReadyResult:
    """Parsed response from GET /internal/ready."""

    status: str
    model_version: str
    model_loaded: bool
    metrics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MLScoreResult:
    """Parsed response from POST /internal/score."""

    model_version: str
    inference_ms: float
    probabilities: list[float]


class MLServiceClient:
    """Single pooled httpx.AsyncClient wrapper for internal ML service calls."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: httpx.Timeout = DEFAULT_ML_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
            ),
        )

    async def close(self) -> None:
        """Close the underlying httpx client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def check_ready(
        self, request_id: str | None = None
    ) -> MLReadyResult:
        """Call GET /internal/ready and verify the model is loaded and ready."""
        headers: dict[str, str] = {}
        if request_id:
            headers["X-Request-ID"] = request_id

        try:
            response = await self._client.get(
                "/internal/ready", headers=headers
            )
        except httpx.TimeoutException as exc:
            raise MLServiceTimeoutError(
                "ML service readiness check timed out."
            ) from exc
        except httpx.HTTPError as exc:
            raise MLServiceUnavailableError(
                f"ML service readiness check failed: {exc}"
            ) from exc

        if response.status_code != 200:
            raise MLServiceUnavailableError(
                f"ML service returned HTTP {response.status_code} on /internal/ready."
            )

        try:
            data = response.json()
            result = MLReadyResult(
                status=str(data["status"]),
                model_version=str(data["model_version"]),
                model_loaded=bool(data["model_loaded"]),
                metrics=dict(data.get("metrics", {})),
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise MLServiceUnavailableError(
                "ML service returned malformed /internal/ready payload."
            ) from exc

        if not result.model_loaded or result.status != "ready":
            raise MLServiceUnavailableError(
                "ML service model is not ready for inference."
            )
        return result

    async def score(
        self,
        records: list[dict[str, Any]],
        request_id: str,
    ) -> MLScoreResult:
        """Call POST /internal/score with feature records and X-Request-ID."""
        headers = {"X-Request-ID": request_id}
        payload = {"records": records}

        try:
            response = await self._client.post(
                "/internal/score",
                json=payload,
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise MLServiceTimeoutError(
                "ML service inference request timed out."
            ) from exc
        except httpx.HTTPError as exc:
            raise MLServiceUnavailableError(
                f"ML service inference request failed: {exc}"
            ) from exc

        if response.status_code != 200:
            raise MLServiceUnavailableError(
                f"ML service returned HTTP {response.status_code} on /internal/score."
            )

        try:
            data = response.json()
            raw_scores = data["scores"]
            if not isinstance(raw_scores, list) or len(raw_scores) != len(
                records
            ):
                raise ValueError("Score count mismatch")
            probabilities = [
                float(item["approval_probability"]) for item in raw_scores
            ]
            return MLScoreResult(
                model_version=str(data["model_version"]),
                inference_ms=float(data["inference_ms"]),
                probabilities=probabilities,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise MLServiceUnavailableError(
                "ML service returned malformed /internal/score payload."
            ) from exc
