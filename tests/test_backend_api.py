"""Unit and integration tests for the public backend API gateway (backend-api)."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
ML_SERVICE_DIR = REPO_ROOT / "ml-service"
BACKEND_API_DIR = REPO_ROOT / "backend-api"

TEST_API_KEY = "test-underwriting-api-key-001"
AUTH_HEADERS = {"X-API-Key": TEST_API_KEY}

APPROVED_PAYLOAD: dict[str, Any] = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000,
}

REJECTED_PAYLOAD: dict[str, Any] = {
    "no_of_dependents": 4,
    "education": "Not Graduate",
    "self_employed": "Yes",
    "income_annum": 2500000,
    "loan_amount": 15000000,
    "loan_term": 16,
    "cibil_score": 380,
    "residential_assets_value": 500000,
    "commercial_assets_value": 200000,
    "luxury_assets_value": 400000,
    "bank_asset_value": 100000,
}

MANUAL_REVIEW_PAYLOAD: dict[str, Any] = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 5400000,
    "loan_amount": 16200000,
    "loan_term": 8,
    "cibil_score": 550,
    "residential_assets_value": 4500000,
    "commercial_assets_value": 2100000,
    "luxury_assets_value": 8200000,
    "bank_asset_value": 2800000,
}


def _purge_app_modules() -> None:
    for mod_name in list(sys.modules):
        if mod_name == "app" or mod_name.startswith("app."):
            sys.modules.pop(mod_name, None)


def _import_backend_modules() -> dict[str, Any]:
    """Import backend-api's `app.*` package cleanly without colliding with ml-service."""
    ml_dir = str(ML_SERVICE_DIR)
    backend_dir = str(BACKEND_API_DIR)
    sys.path[:] = [p for p in sys.path if p not in (ml_dir, backend_dir)]
    sys.path.insert(0, backend_dir)
    _purge_app_modules()

    config_mod = importlib.import_module("app.core.config")
    models_mod = importlib.import_module("app.db.models")
    session_mod = importlib.import_module("app.db.session")
    ml_client_mod = importlib.import_module("app.services.ml_client")
    main_mod = importlib.import_module("app.main")
    return {
        "config": config_mod,
        "models": models_mod,
        "session": session_mod,
        "ml_client": ml_client_mod,
        "main": main_mod,
    }


async def _init_sqlite_schema(database_url: str, session_mod: Any, models_mod: Any) -> None:
    engine = session_mod.create_db_engine(database_url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(models_mod.Base.metadata.create_all)
    finally:
        await engine.dispose()


class FakeMLServiceController:
    """Controllable mock transport backing a real MLServiceClient."""

    def __init__(self) -> None:
        self.healthy: bool = True
        self.model_version: str = "v1.0.0"
        self.inference_ms: float = 4.25
        self.next_probabilities: list[float] | None = None
        self.captured_requests: list[dict[str, Any]] = []

    def _default_probability(self, record: dict[str, Any]) -> float:
        cibil = float(record.get("cibil_score") or 500)
        if cibil >= 650:
            return 0.92
        if cibil >= 500:
            return 0.52
        return 0.18

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/internal/ready":
            if not self.healthy:
                return httpx.Response(503, json={"detail": "Model is not loaded"})
            return httpx.Response(
                200,
                json={
                    "status": "ready",
                    "model_version": self.model_version,
                    "model_loaded": True,
                    "metrics": {"accuracy": 0.9871, "roc_auc": 0.9989},
                },
            )

        if request.url.path == "/internal/score":
            body = json.loads(request.content.decode("utf-8"))
            records = body["records"]
            self.captured_requests.append(
                {
                    "records": records,
                    "request_id": request.headers.get("X-Request-ID"),
                }
            )
            if self.next_probabilities is not None:
                probs = list(self.next_probabilities)
                self.next_probabilities = None
            else:
                probs = [self._default_probability(rec) for rec in records]

            return httpx.Response(
                200,
                json={
                    "model_version": self.model_version,
                    "inference_ms": self.inference_ms,
                    "scores": [{"approval_probability": p} for p in probs],
                },
            )

        return httpx.Response(404, json={"detail": "Not found"})


@pytest.fixture(scope="module")
def backend_modules() -> dict[str, Any]:
    modules = _import_backend_modules()
    yield modules
    _purge_app_modules()


@pytest.fixture()
def api_client(
    backend_modules: dict[str, Any],
    tmp_path: Path,
):
    """Isolated FastAPI TestClient backed by a fresh async SQLite DB and mocked ML service."""
    db_file = tmp_path / "test_predictions.db"
    database_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    asyncio.run(
        _init_sqlite_schema(
            database_url,
            backend_modules["session"],
            backend_modules["models"],
        )
    )

    controller = FakeMLServiceController()
    transport = httpx.MockTransport(controller.handler)
    mock_http_client = httpx.AsyncClient(
        base_url="http://ml-service.test",
        transport=transport,
    )
    ml_client = backend_modules["ml_client"].MLServiceClient(
        base_url="http://ml-service.test",
        client=mock_http_client,
    )

    settings = backend_modules["config"].Settings(
        DATABASE_URL=database_url,
        ML_SERVICE_URL="http://ml-service.test",
        API_KEY=TEST_API_KEY,
        APPROVAL_THRESHOLD=0.60,
        MANUAL_REVIEW_LOW=0.45,
        LOG_LEVEL="WARNING",
    )
    app = backend_modules["main"].create_app(
        settings=settings,
        ml_client=ml_client,
    )

    with TestClient(app) as client:
        yield client, controller

    asyncio.run(mock_http_client.aclose())


def test_predict_approved(api_client) -> None:
    client, controller = api_client
    controller.next_probabilities = [0.94]

    resp = client.post(
        "/api/v1/predict",
        json=APPROVED_PAYLOAD,
        headers={**AUTH_HEADERS, "X-Request-ID": "req-approved-001"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-ID") == "req-approved-001"

    body = resp.json()
    assert uuid.UUID(body["prediction_id"])
    assert body["request_id"] == "req-approved-001"
    assert body["model_version"] == "v1.0.0"
    assert body["decision"] == "Approved"
    assert body["decision_tier"] == "Auto-Approved"
    assert body["approval_probability"] == pytest.approx(0.94, abs=1e-6)
    assert body["threshold_used"] == pytest.approx(0.60, abs=1e-6)
    assert body["loan_to_income"] == pytest.approx(
        round(29900000 / 9600000, 2), abs=1e-6
    )
    assert body["inference_ms"] >= 0.0
    assert body["total_latency_ms"] >= 0.0
    assert body["created_at"]


def test_predict_auto_rejected(api_client) -> None:
    client, controller = api_client
    controller.next_probabilities = [0.18]

    resp = client.post(
        "/api/v1/predict",
        json=REJECTED_PAYLOAD,
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 200

    body = resp.json()
    assert body["decision"] == "Rejected"
    assert body["decision_tier"] == "Auto-Rejected"
    assert body["approval_probability"] < 0.45


def test_predict_manual_review_band(api_client) -> None:
    client, controller = api_client

    for prob in (0.45, 0.52, 0.5999):
        controller.next_probabilities = [prob]
        resp = client.post(
            "/api/v1/predict",
            json=MANUAL_REVIEW_PAYLOAD,
            headers=AUTH_HEADERS,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "Rejected"
        assert body["decision_tier"] == "Manual-Review"


def test_predict_whitespace_padded_strings(api_client) -> None:
    client, controller = api_client
    controller.next_probabilities = [0.85]

    payload = {
        **APPROVED_PAYLOAD,
        "education": " Graduate ",
        "self_employed": " No ",
    }
    resp = client.post("/api/v1/predict", json=payload, headers=AUTH_HEADERS)
    assert resp.status_code == 200

    sent_record = controller.captured_requests[-1]["records"][0]
    assert sent_record["education"] == "Graduate"
    assert sent_record["self_employed"] == "No"


def test_predict_nullable_and_omitted_secondary_fields(api_client) -> None:
    client, controller = api_client
    controller.next_probabilities = [0.81]

    minimal_payload = {
        "cibil_score": 760,
        "income_annum": 6500000,
        "loan_amount": 15000000,
        "loan_term": 10,
        "bank_asset_value": None,
    }
    resp = client.post("/api/v1/predict", json=minimal_payload, headers=AUTH_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["decision"] == "Approved"

    sent_record = controller.captured_requests[-1]["records"][0]
    assert len(sent_record) == 11
    assert sent_record["bank_asset_value"] is None
    assert sent_record["education"] is None
    assert sent_record["self_employed"] is None
    assert sent_record["no_of_dependents"] is None


def test_predict_out_of_range_cibil_returns_422(api_client) -> None:
    client, _ = api_client
    invalid_payload = {**APPROVED_PAYLOAD, "cibil_score": 1200}

    resp = client.post("/api/v1/predict", json=invalid_payload, headers=AUTH_HEADERS)
    assert resp.status_code == 422


def test_missing_and_wrong_api_key_return_401(api_client) -> None:
    client, _ = api_client

    # Missing header
    resp_missing = client.post("/api/v1/predict", json=APPROVED_PAYLOAD)
    assert resp_missing.status_code == 401

    # Wrong header
    resp_wrong = client.post(
        "/api/v1/predict",
        json=APPROVED_PAYLOAD,
        headers={"X-API-Key": "wrong-key"},
    )
    assert resp_wrong.status_code == 401

    # Protected GET endpoints also reject missing key
    assert client.get("/api/v1/analytics/summary").status_code == 401
    assert client.get(f"/api/v1/predictions/{uuid.uuid4()}").status_code == 401


def test_batch_predict_and_500_cap_validation(api_client) -> None:
    client, controller = api_client
    controller.next_probabilities = [0.91, 0.50, 0.15]

    batch_payload = {
        "applications": [
            APPROVED_PAYLOAD,
            MANUAL_REVIEW_PAYLOAD,
            REJECTED_PAYLOAD,
        ]
    }
    resp = client.post(
        "/api/v1/predict/batch",
        json=batch_payload,
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 200

    body = resp.json()
    assert body["model_version"] == "v1.0.0"
    assert body["count"] == 3
    assert len(body["predictions"]) == 3
    assert [p["decision_tier"] for p in body["predictions"]] == [
        "Auto-Approved",
        "Manual-Review",
        "Auto-Rejected",
    ]
    assert [p["decision"] for p in body["predictions"]] == [
        "Approved",
        "Rejected",
        "Rejected",
    ]

    # Exceeding 500-application cap must fail validation with 422
    oversized_payload = {
        "applications": [
            {
                "cibil_score": 700,
                "income_annum": 5000000,
                "loan_amount": 10000000,
                "loan_term": 10,
            }
            for _ in range(501)
        ]
    }
    resp_over = client.post(
        "/api/v1/predict/batch",
        json=oversized_payload,
        headers=AUTH_HEADERS,
    )
    assert resp_over.status_code == 422


def test_db_persistence_lookup_and_analytics_summary(api_client) -> None:
    client, controller = api_client

    # Persist 3 predictions across all 3 tiers: Approved (778), Manual-Review (550), Rejected (380)
    controller.next_probabilities = [0.90]
    r_approved = client.post("/api/v1/predict", json=APPROVED_PAYLOAD, headers=AUTH_HEADERS)
    assert r_approved.status_code == 200
    approved_id = r_approved.json()["prediction_id"]

    controller.next_probabilities = [0.51]
    r_manual = client.post("/api/v1/predict", json=MANUAL_REVIEW_PAYLOAD, headers=AUTH_HEADERS)
    assert r_manual.status_code == 200

    controller.next_probabilities = [0.12]
    r_rejected = client.post("/api/v1/predict", json=REJECTED_PAYLOAD, headers=AUTH_HEADERS)
    assert r_rejected.status_code == 200

    # Verify lookup by prediction_id
    r_get = client.get(f"/api/v1/predictions/{approved_id}", headers=AUTH_HEADERS)
    assert r_get.status_code == 200
    detail = r_get.json()
    assert detail["prediction_id"] == approved_id
    assert detail["decision"] == "Approved"
    assert detail["decision_tier"] == "Auto-Approved"
    assert detail["cibil_score"] == 778
    assert detail["input_payload"]["cibil_score"] == 778
    assert detail["input_payload"]["education"] == "Graduate"

    # Unknown UUID returns 404
    r_missing = client.get(f"/api/v1/predictions/{uuid.uuid4()}", headers=AUTH_HEADERS)
    assert r_missing.status_code == 404

    # Verify analytics summary aggregates
    r_summary = client.get("/api/v1/analytics/summary", headers=AUTH_HEADERS)
    assert r_summary.status_code == 200
    summary = r_summary.json()
    assert summary["volume"] == 3
    assert summary["approval_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["manual_review_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["avg_cibil_score"] == pytest.approx((778 + 550 + 380) / 3, abs=0.05)
    assert summary["p95_latency_ms"] >= 0.0


def test_health_200_when_healthy_and_503_when_ml_unhealthy(api_client) -> None:
    client, controller = api_client

    # Public endpoint (no X-API-Key required)
    controller.healthy = True
    resp_ok = client.get("/health")
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["status"] == "ok"
    assert body_ok["database"] == "ok"
    assert body_ok["ml_service"] == "ok"
    assert body_ok["model_version"] == "v1.0.0"

    # When ML service becomes unhealthy, /health returns 503
    controller.healthy = False
    resp_fail = client.get("/health")
    assert resp_fail.status_code == 503
    body_fail = resp_fail.json()
    assert body_fail["status"] == "degraded"
    assert body_fail["database"] == "ok"
    assert body_fail["ml_service"] == "unavailable"
