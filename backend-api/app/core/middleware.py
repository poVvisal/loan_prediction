"""ASGI middleware for X-Request-ID propagation and structured JSON access logs."""

from __future__ import annotations

import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("backend_api.access")


class RequestContextMiddleware:
    """Bind X-Request-ID to request state, response headers, and JSON access logs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._extract_or_generate_request_id(scope)
        scope.setdefault("state", {})["request_id"] = request_id

        start_time = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = list(message.get("headers", []))
                headers = [
                    (k, v) for (k, v) in headers if k.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            logger.info(
                "http_request",
                extra={
                    "request_id": request_id,
                    "method": scope.get("method", ""),
                    "path": scope.get("path", ""),
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                },
            )

    @staticmethod
    def _extract_or_generate_request_id(scope: Scope) -> str:
        raw_headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
        for name, value in raw_headers:
            if name.lower() == b"x-request-id":
                candidate = value.decode("latin-1", errors="ignore").strip()
                if candidate and len(candidate) <= 64:
                    return candidate
                break
        return str(uuid.uuid4())
