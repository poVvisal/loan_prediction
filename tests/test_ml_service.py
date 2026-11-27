"""Unit and integration tests for the internal ML scoring service (ml-service)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
ML_SERVICE_DIR = REPO_ROOT / "ml-service"
BACKEND_API_DIR = REPO_ROOT / "backend-api"
REAL_ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
MODEL_VERSION = "v1.0.0"

CANONICAL_FEATURES: list[str] = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

SAMPLE_RECORD: dict[str, Any] = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000.0,
    "loan_amount": 29900000.0,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000.0,
    "commercial_assets_value": 17600000.0,
    "luxury_assets_value": 22700000.0,
    "bank_asset_value": 8000000.0,
}


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _purge_app_modules() -> None:
    for mod_name in list(sys.modules):
        if mod_name == "app" or mod_name.startswith("app."):
            sys.modules.pop(mod_name, None)


def _import_ml_service_modules() -> dict[str, Any]:
    """Import ml-service's `app.*` package cleanly without colliding with backend-api."""
    ml_dir = str(ML_SERVICE_DIR)
    backend_dir = str(BACKEND_API_DIR)
    sys.path[:] = [p for p in sys.path if p not in (ml_dir, backend_dir)]
    sys.path.insert(0, ml_dir)
    _purge_app_modules()

    config_mod = importlib.import_module("app.config")
    registry_mod = importlib.import_module("app.registry")
    main_mod = importlib.import_module("app.main")
    return {
        "config": config_mod,
        "registry": registry_mod,
        "main": main_mod,
    }


def _can_use_real_artifact(artifacts_root: Path, version: str) -> bool:
    """Return True iff the real v1.0.0 artifact exists, has manifest, loads, and scores."""
    version_dir = artifacts_root / version
    required = (
        "loan_pipeline.joblib",
        "feature_order.json",
        "metrics.json",
        "manifest.json",
    )
    if not all((version_dir / name).is_file() for name in required):
        return False

    try:
        feature_order = json.loads(
            (version_dir / "feature_order.json").read_text(encoding="utf-8")
        )
        pipeline = joblib.load(version_dir / "loan_pipeline.joblib")
        smoke_df = pd.DataFrame([SAMPLE_RECORD], columns=feature_order)
        probs = pipeline.predict_proba(smoke_df)
        return probs.shape == (1, 2) and np.isfinite(probs[0, 1])
    except Exception:  # noqa: BLE001
        return False


def _create_synthetic_artifact_bundle(base_dir: Path, version: str = MODEL_VERSION) -> Path:
    """Write a synthetic scikit-learn Pipeline + metadata + SHA-256 manifest to base_dir."""
    version_dir = base_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n_samples = 120
    cibil = rng.integers(320, 890, size=n_samples)
    income = rng.uniform(1_000_000, 10_000_000, size=n_samples)
    loan_amt = rng.uniform(2_000_000, 30_000_000, size=n_samples)

    df = pd.DataFrame(
        {
            "no_of_dependents": rng.integers(0, 6, size=n_samples).astype(float),
            "education": pd.Series(
                rng.choice(["Graduate", "Not Graduate"], size=n_samples),
                dtype=object,
            ),
            "self_employed": pd.Series(
                rng.choice(["Yes", "No"], size=n_samples),
                dtype=object,
            ),
            "income_annum": income,
            "loan_amount": loan_amt,
            "loan_term": rng.integers(2, 21, size=n_samples).astype(float),
            "cibil_score": cibil.astype(float),
            "residential_assets_value": rng.uniform(0, 20_000_000, size=n_samples),
            "commercial_assets_value": rng.uniform(0, 15_000_000, size=n_samples),
            "luxury_assets_value": rng.uniform(0, 25_000_000, size=n_samples),
            "bank_asset_value": rng.uniform(0, 10_000_000, size=n_samples),
        },
        columns=CANONICAL_FEATURES,
    )
    # Introduce a few NaNs so SimpleImputer learns realistic fill values
    df.loc[0, "bank_asset_value"] = np.nan
    df.loc[1, "education"] = np.nan
    y = (cibil >= 550).astype(int)

    categorical_cols = ["education", "self_employed"]
    numeric_cols = [col for col in CANONICAL_FEATURES if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipeline.fit(df, y)

    pipeline_path = version_dir / "loan_pipeline.joblib"
    feature_order_path = version_dir / "feature_order.json"
    metrics_path = version_dir / "metrics.json"
    manifest_path = version_dir / "manifest.json"

    joblib.dump(pipeline, pipeline_path)
    feature_order_path.write_text(
        json.dumps(CANONICAL_FEATURES), encoding="utf-8"
    )
    metrics_path.write_text(
        json.dumps(
            {
                "model": "SyntheticFallbackLogReg",
                "accuracy": 0.95,
                "roc_auc": 0.98,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = {
        "model_version": version,
        "files": {
            "loan_pipeline.joblib": _sha256_file(pipeline_path),
            "feature_order.json": _sha256_file(feature_order_path),
            "metrics.json": _sha256_file(metrics_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return base_dir


@pytest.fixture(scope="module")
def ml_modules() -> dict[str, Any]:
    modules = _import_ml_service_modules()
    yield modules
    _purge_app_modules()


@pytest.fixture(scope="module")
def artifact_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Use real ./artifacts/v1.0.0 if loadable in this runtime, else synthetic fallback."""
    if _can_use_real_artifact(REAL_ARTIFACTS_ROOT, MODEL_VERSION):
        return REAL_ARTIFACTS_ROOT
    fallback_dir = tmp_path_factory.mktemp("synthetic_artifacts")
    return _create_synthetic_artifact_bundle(fallback_dir, MODEL_VERSION)


@pytest.fixture(scope="module")
def ml_app_and_client(ml_modules: dict[str, Any], artifact_root: Path):
    settings_cls = ml_modules["config"].Settings
    create_app = ml_modules["main"].create_app

    settings = settings_cls(
        model_version=MODEL_VERSION,
        artifact_source="local",
        local_artifact_dir=str(artifact_root),
        verify_checksum=True,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        yield app, client


def test_internal_ready_returns_200_with_expected_fields(ml_app_and_client) -> None:
    _, client = ml_app_and_client
    resp = client.get("/internal/ready")
    assert resp.status_code == 200

    body = resp.json()
    assert body["status"] == "ready"
    assert body["model_version"] == MODEL_VERSION
    assert body["model_loaded"] is True
    assert isinstance(body["metrics"], dict)
    assert len(body["metrics"]) > 0


def test_feature_ordering_invariance(ml_app_and_client) -> None:
    _, client = ml_app_and_client

    ordered_record = {key: SAMPLE_RECORD[key] for key in CANONICAL_FEATURES}
    permuted_keys = list(reversed(CANONICAL_FEATURES))
    permuted_record = {key: SAMPLE_RECORD[key] for key in permuted_keys}

    resp_ordered = client.post("/internal/score", json={"records": [ordered_record]})
    resp_permuted = client.post("/internal/score", json={"records": [permuted_record]})

    assert resp_ordered.status_code == 200
    assert resp_permuted.status_code == 200

    body_ordered = resp_ordered.json()
    body_permuted = resp_permuted.json()

    assert body_ordered["model_version"] == MODEL_VERSION
    assert body_ordered["inference_ms"] >= 0.0
    assert len(body_ordered["scores"]) == 1
    assert len(body_permuted["scores"]) == 1

    prob_ordered = body_ordered["scores"][0]["approval_probability"]
    prob_permuted = body_permuted["scores"][0]["approval_probability"]
    assert 0.0 <= prob_ordered <= 1.0
    assert math.isclose(prob_ordered, prob_permuted, rel_tol=1e-9, abs_tol=1e-9)


def test_null_imputation_and_missing_secondary_keys(ml_app_and_client) -> None:
    _, client = ml_app_and_client

    partial_record = {
        "cibil_score": 740,
        "income_annum": 7200000.0,
        "loan_amount": 18000000.0,
        "loan_term": 10,
        "bank_asset_value": None,
        "education": None,
        # Remaining secondary keys intentionally omitted
    }
    resp = client.post("/internal/score", json={"records": [partial_record]})
    assert resp.status_code == 200

    body = resp.json()
    assert len(body["scores"]) == 1
    prob = body["scores"][0]["approval_probability"]
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_request_id_header_propagation(ml_app_and_client) -> None:
    _, client = ml_app_and_client
    custom_request_id = "req-ml-trace-98765"

    resp_score = client.post(
        "/internal/score",
        json={"records": [SAMPLE_RECORD]},
        headers={"X-Request-ID": custom_request_id},
    )
    assert resp_score.status_code == 200
    assert resp_score.headers.get("X-Request-ID") == custom_request_id

    resp_ready = client.get(
        "/internal/ready",
        headers={"X-Request-ID": custom_request_id},
    )
    assert resp_ready.status_code == 200
    assert resp_ready.headers.get("X-Request-ID") == custom_request_id

    resp_generated = client.get("/internal/ready")
    assert resp_generated.status_code == 200
    assert resp_generated.headers.get("X-Request-ID")


def test_sha256_verification_fails_fast_on_tampered_manifest(
    ml_modules: dict[str, Any],
    artifact_root: Path,
    tmp_path: Path,
) -> None:
    settings_cls = ml_modules["config"].Settings
    registry_mod = ml_modules["registry"]
    create_app = ml_modules["main"].create_app

    tampered_root = tmp_path / "tampered_artifacts"
    tampered_version_dir = tampered_root / MODEL_VERSION
    shutil.copytree(artifact_root / MODEL_VERSION, tampered_version_dir)

    manifest_path = tampered_version_dir / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["files"]["loan_pipeline.joblib"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    tampered_settings = settings_cls(
        model_version=MODEL_VERSION,
        artifact_source="local",
        local_artifact_dir=str(tampered_root),
        verify_checksum=True,
    )

    with pytest.raises(registry_mod.ArtifactVerificationError):
        registry_mod.load_model(tampered_settings)

    tampered_app = create_app(settings=tampered_settings)
    with pytest.raises(registry_mod.ArtifactVerificationError), TestClient(tampered_app):
        pass


def test_score_endpoint_handler_is_synchronous(ml_app_and_client) -> None:
    app, _ = ml_app_and_client

    score_routes = [
        route
        for route in app.routes
        if getattr(route, "path", None) == "/internal/score"
        and "POST" in getattr(route, "methods", set())
    ]
    assert len(score_routes) == 1
    endpoint = score_routes[0].endpoint
    assert not inspect.iscoroutinefunction(endpoint), (
        "POST /internal/score must be a synchronous `def` so CPU-bound "
        "scikit-learn inference runs in FastAPI's threadpool."
    )
