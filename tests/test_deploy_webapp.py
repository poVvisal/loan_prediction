"""Comprehensive pytest suite for the standalone 2submit/deploy FastAPI Web App."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_APP_PATH = REPO_ROOT / "2submit" / "deploy" / "app.py"

BANNED_DASHES = ("--", "\u2014", "\u2013")


def load_deploy_module():
    module_name = "deploy_webapp_app"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, DEPLOY_APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def assert_no_banned_dashes(obj: Any, path: str = "root") -> None:
    if isinstance(obj, str):
        for bad in BANNED_DASHES:
            assert bad not in obj, f"Banned dash {bad!r} found at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_banned_dashes(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_banned_dashes(item, f"{path}[{idx}]")


@pytest.fixture(scope="module")
def deploy_module():
    return load_deploy_module()


@pytest.fixture(scope="module")
def client(deploy_module):
    with TestClient(deploy_module.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def reset_rate_limiter(deploy_module):
    deploy_module.app.state.rate_limiter.reset()
    yield
    deploy_module.app.state.rate_limiter.reset()


def test_root_serves_html_and_static_assets(client: TestClient):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Who Gets the Loan?" in resp.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers["content-type"]

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers["content-type"]


def test_health_reports_all_four_models_loaded(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["training_strategy"] == "random_undersampling_50_50"
    assert data["models_loaded"] == [
        "stacking",
        "random_forest",
        "gradient_boosting",
        "decision_tree",
    ]


def test_model_info_backward_compatibility(client: TestClient):
    resp = client.get("/model-info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision_threshold"] == 0.5
    assert data["feature_count"] == 11
    assert len(data["feature_order"]) == 11
    assert "cibil_score" in data["feature_order"]
    assert data["metrics"]["accuracy"] == pytest.approx(0.9813, abs=1e-4)
    assert data["metrics"]["roc_auc"] == pytest.approx(0.9987, abs=1e-4)
    assert data["metrics"]["pr_auc"] == pytest.approx(0.9992, abs=1e-4)


def test_api_config_structure_ranges_and_eight_presets(client: TestClient):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    data = resp.json()

    # Zero banned dashes anywhere in config strings
    assert_no_banned_dashes(data)

    # Currency config
    currency = data["currency"]
    assert currency["primary"] == "INR"
    assert currency["symbol"] == "\u20b9"
    assert currency["secondary"] == "USD"
    assert currency["usd_rate"] == 85.0
    assert "85" in currency["rate_note"]

    # Threshold and dataset stats
    assert data["threshold"] == 0.5
    stats = data["dataset_stats"]
    assert stats["rows"] == 4269
    assert stats["features"] == 11
    assert stats["test_rows"] == 854
    assert stats["test_accuracy"] == pytest.approx(0.9813, abs=1e-4)
    assert stats["test_roc_auc"] == pytest.approx(0.9987, abs=1e-4)
    assert stats["test_pr_auc"] == pytest.approx(0.9992, abs=1e-4)

    # Ranges
    expected_range_fields = {
        "cibil_score",
        "loan_term",
        "no_of_dependents",
        "income_annum",
        "loan_amount",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value",
    }
    assert set(data["ranges"].keys()) == expected_range_fields
    for field, cfg in data["ranges"].items():
        for key in ("min", "max", "median", "step", "unit", "nullable", "hard_min", "hard_max", "hint"):
            assert key in cfg, f"Missing {key} in ranges.{field}"

    # 8 presets
    presets = data["presets"]
    assert len(presets) == 8
    preset_ids = [p["id"] for p in presets]
    assert preset_ids == [
        "strong_approval",
        "clear_rejection",
        "short_term_rescue",
        "borderline_split",
        "high_income_low_credit",
        "education_parity",
        "missing_assets",
        "invalid_demo",
    ]
    valid_presets = [p for p in presets if not p["expect_validation_error"]]
    invalid_presets = [p for p in presets if p["expect_validation_error"]]
    assert len(valid_presets) == 7
    assert len(invalid_presets) == 1
    assert invalid_presets[0]["id"] == "invalid_demo"


def test_predict_backward_compatible_schema(client: TestClient):
    config = client.get("/api/config").json()
    presets = {p["id"]: p for p in config["presets"]}

    # Strong Approval
    r_ok = client.post("/predict", json=presets["strong_approval"]["payload"])
    assert r_ok.status_code == 200
    body_ok = r_ok.json()
    assert set(body_ok.keys()) == {
        "prediction",
        "approval_probability",
        "confidence_band",
        "threshold",
        "model_name",
        "inference_ms",
    }
    assert body_ok["prediction"] == "Approved"
    assert body_ok["approval_probability"] > 0.90
    assert body_ok["confidence_band"] == "High Confidence"

    # Clear Rejection
    r_rej = client.post("/predict", json=presets["clear_rejection"]["payload"])
    assert r_rej.status_code == 200
    body_rej = r_rej.json()
    assert body_rej["prediction"] == "Rejected"
    assert body_rej["approval_probability"] < 0.10
    assert body_rej["confidence_band"] == "High Confidence"


def test_committee_all_seven_valid_presets(client: TestClient):
    config = client.get("/api/config").json()
    presets = {p["id"]: p for p in config["presets"]}

    results_by_id: dict[str, dict[str, Any]] = {}
    for pid, preset in presets.items():
        if preset["expect_validation_error"]:
            continue
        resp = client.post("/predict/committee", json=preset["payload"])
        assert resp.status_code == 200, f"Preset {pid} failed: {resp.text}"
        data = resp.json()
        assert_no_banned_dashes(data, path=f"committee[{pid}]")

        # Validate schema and invariants
        assert data["prediction"] == preset["expected_outcome"], (
            f"Preset {pid} predicted {data['prediction']}, expected {preset['expected_outcome']}"
        )
        assert 0.0 <= data["approval_probability"] <= 1.0
        assert data["threshold"] == 0.5
        assert data["inference_ms"] >= 0.0
        assert data["consensus"]["total_voters"] == 3
        assert (
            data["consensus"]["approved_votes"] + data["consensus"]["rejected_votes"] == 3
        )
        assert len(data["committee"]) == 3
        assert [m["id"] for m in data["committee"]] == [
            "random_forest",
            "gradient_boosting",
            "decision_tree",
        ]
        # Verify meta weights ordering (RF > GB > DT)
        weights = [m["meta_weight"] for m in data["committee"]]
        assert weights[0] > weights[1] > weights[2] > 0
        for member in data["committee"]:
            assert 0.0 <= member["approval_probability"] <= 1.0
            assert member["cv_f1"] > 0.9
            assert member["test_accuracy"] > 0.9
            assert member["test_roc_auc"] > 0.9

        assert 3 <= len(data["drivers"]) <= 4
        for drv in data["drivers"]:
            assert drv["tone"] in ("positive", "negative", "neutral", "warning")
            assert len(drv["text"]) > 10

        results_by_id[pid] = data

    # Preset-specific behavioral assertions
    # 1. Strong Approval: unanimous 3/3 Approved
    assert results_by_id["strong_approval"]["consensus"]["approved_votes"] == 3
    assert results_by_id["strong_approval"]["confidence_band"] == "High Confidence"

    # 2. Clear Rejection: unanimous 0/3 Approved
    assert results_by_id["clear_rejection"]["consensus"]["rejected_votes"] == 3
    assert results_by_id["clear_rejection"]["confidence_band"] == "High Confidence"

    # 3. Short-Term Rescue: Low CIBIL (< 550) genuinely flips to Approved, and term=14 flips back to Rejected
    assert presets["short_term_rescue"]["payload"]["cibil_score"] < 550
    assert results_by_id["short_term_rescue"]["prediction"] == "Approved"
    long_term_counterfactual = dict(presets["short_term_rescue"]["payload"], loan_term=14)
    r_flip = client.post("/predict/committee", json=long_term_counterfactual)
    assert r_flip.status_code == 200
    assert r_flip.json()["prediction"] == "Rejected"

    # 4. Borderline Split Vote: true Borderline confidence band AND genuine split vote across base models
    split_res = results_by_id["borderline_split"]
    assert split_res["confidence_band"] == "Borderline"
    assert split_res["consensus"]["approved_votes"] in (1, 2)
    assert split_res["consensus"]["rejected_votes"] in (1, 2)

    # 5. High Income Low Credit: rejected despite top income
    assert results_by_id["high_income_low_credit"]["prediction"] == "Rejected"
    assert results_by_id["high_income_low_credit"]["consensus"]["rejected_votes"] == 3

    # 6. Education Parity: almost identical probability to Strong Approval
    p_strong = results_by_id["strong_approval"]["approval_probability"]
    p_parity = results_by_id["education_parity"]["approval_probability"]
    assert abs(p_strong - p_parity) < 0.02

    # 7. Missing Assets: all 4 asset fields reported as imputed + IMPUTED ASSETS driver bullet
    missing_res = results_by_id["missing_assets"]
    assert missing_res["prediction"] == "Approved"
    assert set(missing_res["imputed_fields"]) == {
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value",
    }
    assert any(d["tag"] == "IMPUTED ASSETS" for d in missing_res["drivers"])
    assert len(missing_res["drivers"]) == 4


def test_invalid_preset_triggers_http_422(client: TestClient):
    config = client.get("/api/config").json()
    invalid_preset = next(p for p in config["presets"] if p["id"] == "invalid_demo")
    assert invalid_preset["expect_validation_error"] is True

    for endpoint in ("/predict", "/predict/committee"):
        resp = client.post(endpoint, json=invalid_preset["payload"])
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        failing_fields = {err["loc"][-1] for err in detail if err.get("loc")}
        assert {"cibil_score", "income_annum", "loan_term"}.issubset(failing_fields)


def test_predict_batch_and_null_imputation(client: TestClient):
    config = client.get("/api/config").json()
    presets = {p["id"]: p for p in config["presets"]}
    batch_payload = {
        "applications": [
            presets["strong_approval"]["payload"],
            presets["clear_rejection"]["payload"],
            presets["missing_assets"]["payload"],
        ]
    }
    resp = client.post("/predict/batch", json=batch_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    assert data["approved_count"] == 2
    assert data["rejected_count"] == 1
    assert len(data["results"]) == 3

    # Empty batch must fail with 422
    empty_resp = client.post("/predict/batch", json={"applications": []})
    assert empty_resp.status_code == 422


def test_rate_limiting_returns_429_on_predict_only(client: TestClient, deploy_module):
    config = client.get("/api/config").json()
    valid_payload = config["presets"][0]["payload"]
    limiter = deploy_module.app.state.rate_limiter
    original_limit = limiter.max_requests

    try:
        limiter.max_requests = 3
        limiter.reset()

        for _ in range(3):
            r = client.post("/predict/committee", json=valid_payload)
            assert r.status_code == 200

        r_limited = client.post("/predict/committee", json=valid_payload)
        assert r_limited.status_code == 429
        assert r_limited.json() == {
            "detail": "Rate limit exceeded. Please wait a few seconds and try again."
        }
        assert int(r_limited.headers["retry-after"]) >= 1

        # Also applies to /predict
        r_limited_single = client.post("/predict", json=valid_payload)
        assert r_limited_single.status_code == 429

        # Non-predict GET endpoints are NOT blocked by the predict rate limiter
        assert client.get("/health").status_code == 200
        assert client.get("/api/config").status_code == 200
        assert client.get("/").status_code == 200
    finally:
        limiter.max_requests = original_limit
        limiter.reset()
