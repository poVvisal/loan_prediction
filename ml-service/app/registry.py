"""Model artifact loading, S3 synchronization, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .config import Settings

PIPELINE_FILENAME = "loan_pipeline.joblib"
FEATURE_ORDER_FILENAME = "feature_order.json"
METRICS_FILENAME = "metrics.json"
MANIFEST_FILENAME = "manifest.json"

REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    PIPELINE_FILENAME,
    FEATURE_ORDER_FILENAME,
    METRICS_FILENAME,
)


class ArtifactVerificationError(ValueError):
    """Raised when model artifacts fail integrity or manifest validation."""


@dataclass(frozen=True)
class LoadedModel:
    """In-memory representation of a verified, loaded model version."""

    pipeline: Any
    feature_order: list[str]
    metrics: dict[str, Any]
    model_version: str


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_expected_digests(manifest_data: Any) -> dict[str, str]:
    """Parse canonical and nested SHA-256 manifest formats.

    Canonical format:
        {"model_version": "v1.0.0", "files": {"loan_pipeline.joblib": "<hex>", ...}}

    Also supports:
        {"files": {"loan_pipeline.joblib": {"sha256": "<hex>"}, ...}}
        {"sha256": {"loan_pipeline.joblib": "<hex>", ...}}
    """
    if not isinstance(manifest_data, dict):
        raise ArtifactVerificationError("manifest.json must contain a JSON object.")

    raw_mapping = manifest_data.get("files")
    if not isinstance(raw_mapping, dict):
        raw_mapping = manifest_data.get("sha256")
    if not isinstance(raw_mapping, dict):
        raise ArtifactVerificationError(
            "manifest.json must contain a 'files' (or 'sha256') object mapping filenames to SHA-256 digests."
        )

    digests: dict[str, str] = {}
    for filename, value in raw_mapping.items():
        if isinstance(value, str) and value.strip():
            digests[filename] = value.strip().lower()
        elif isinstance(value, dict) and isinstance(value.get("sha256"), str) and value["sha256"].strip():
            digests[filename] = value["sha256"].strip().lower()
    return digests


def verify_manifest(artifact_dir: Path) -> None:
    """Verify SHA-256 checksums of all required artifacts against manifest.json."""
    manifest_path = artifact_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ArtifactVerificationError(
            f"Checksum verification enabled but manifest not found: {manifest_path}"
        )

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactVerificationError(
            f"Failed to parse manifest JSON at {manifest_path}: {exc}"
        ) from exc

    expected_digests = _extract_expected_digests(manifest_data)

    for filename in REQUIRED_ARTIFACT_FILES:
        expected = expected_digests.get(filename)
        if not expected:
            raise ArtifactVerificationError(
                f"Manifest {manifest_path} is missing SHA-256 entry for {filename!r}."
            )

        target_path = artifact_dir / filename
        if not target_path.is_file():
            raise ArtifactVerificationError(
                f"Required artifact file is missing: {target_path}"
            )

        actual = compute_sha256(target_path)
        if not hmac.compare_digest(actual.lower(), expected):
            raise ArtifactVerificationError(
                f"SHA-256 checksum mismatch for {filename}: "
                f"expected {expected}, got {actual}."
            )


def _download_from_s3(settings: Settings) -> Path:
    """Download model artifacts from S3 using the boto3 default credential chain."""
    if not settings.s3_bucket:
        raise ValueError("S3_BUCKET must be configured when ARTIFACT_SOURCE='s3'.")

    import boto3

    cache_dir = Path(settings.model_cache_dir) / settings.model_version
    cache_dir.mkdir(parents=True, exist_ok=True)

    s3_client = boto3.client("s3", region_name=settings.aws_region)
    files_to_fetch = list(REQUIRED_ARTIFACT_FILES)
    if settings.verify_checksum:
        files_to_fetch.append(MANIFEST_FILENAME)

    for filename in files_to_fetch:
        s3_key = f"models/{settings.model_version}/{filename}"
        dest_path = cache_dir / filename
        tmp_path = cache_dir / f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            s3_client.download_file(settings.s3_bucket, s3_key, str(tmp_path))
            os.replace(tmp_path, dest_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return cache_dir


def resolve_artifact_dir(settings: Settings) -> Path:
    """Resolve the local directory containing model artifacts for the active source."""
    if settings.artifact_source == "local":
        artifact_dir = Path(settings.local_artifact_dir) / settings.model_version
        if not artifact_dir.is_dir():
            raise FileNotFoundError(
                f"Local model artifact directory does not exist: {artifact_dir}"
            )
        return artifact_dir

    if settings.artifact_source == "s3":
        return _download_from_s3(settings)

    raise ValueError(f"Unsupported ARTIFACT_SOURCE: {settings.artifact_source!r}")


def load_model(settings: Settings) -> LoadedModel:
    """Resolve, optionally verify, and load model pipeline and metadata."""
    artifact_dir = resolve_artifact_dir(settings)

    if settings.verify_checksum:
        verify_manifest(artifact_dir)

    for filename in REQUIRED_ARTIFACT_FILES:
        file_path = artifact_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Required model artifact not found: {file_path}")

    feature_order_raw = json.loads(
        (artifact_dir / FEATURE_ORDER_FILENAME).read_text(encoding="utf-8")
    )
    if not isinstance(feature_order_raw, list) or not all(
        isinstance(col, str) for col in feature_order_raw
    ):
        raise ArtifactVerificationError(
            f"{FEATURE_ORDER_FILENAME} must contain a JSON list of feature names."
        )

    metrics_raw = json.loads(
        (artifact_dir / METRICS_FILENAME).read_text(encoding="utf-8")
    )
    if not isinstance(metrics_raw, dict):
        raise ArtifactVerificationError(
            f"{METRICS_FILENAME} must contain a JSON object."
        )

    pipeline = joblib.load(artifact_dir / PIPELINE_FILENAME)

    return LoadedModel(
        pipeline=pipeline,
        feature_order=list(feature_order_raw),
        metrics=metrics_raw,
        model_version=settings.model_version,
    )
