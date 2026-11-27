#!/usr/bin/env python3
"""Package model artifacts by generating manifest.json with SHA-256 checksums
and optionally uploading all artifacts to Amazon S3.

Usage:
    python scripts/package_artifacts.py --artifact-dir artifacts/v1.0.0 --version v1.0.0
    python scripts/package_artifacts.py --artifact-dir artifacts/v1.0.0 --version v1.0.0 \
        --s3-bucket my-bucket --aws-region us-east-1 --upload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "loan_pipeline.joblib",
    "feature_order.json",
    "metrics.json",
)
MANIFEST_FILENAME = "manifest.json"
HASH_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def compute_sha256(file_path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_manifest(artifact_dir: Path, version: str) -> dict[str, object]:
    """Verify required artifacts exist and build the canonical manifest dictionary."""
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {artifact_dir}")

    files_checksums: dict[str, str] = {}
    missing: list[str] = []
    for filename in REQUIRED_ARTIFACTS:
        target = artifact_dir / filename
        if not target.is_file():
            missing.append(str(target))
        else:
            files_checksums[filename] = compute_sha256(target)

    if missing:
        raise FileNotFoundError(f"Missing required artifact file(s): {', '.join(missing)}")

    return {
        "model_version": version,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "files": files_checksums,
    }


def write_manifest(artifact_dir: Path, manifest: dict[str, object]) -> Path:
    """Write canonical manifest.json into artifact_dir."""
    manifest_path = artifact_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def upload_to_s3(
    artifact_dir: Path,
    version: str,
    bucket: str,
    aws_region: str,
) -> list[str]:
    """Upload the 3 model artifacts + manifest.json to s3://<bucket>/models/<version>/."""
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError(
            "boto3 is required when --upload is set. Install it with `pip install boto3`."
        ) from exc

    s3_client = boto3.client("s3", region_name=aws_region)
    uploaded_uris: list[str] = []
    for filename in (*REQUIRED_ARTIFACTS, MANIFEST_FILENAME):
        local_path = artifact_dir / filename
        if not local_path.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {local_path}")
        s3_key = f"models/{version}/{filename}"
        s3_client.upload_file(str(local_path), bucket, s3_key)
        uri = f"s3://{bucket}/{s3_key}"
        uploaded_uris.append(uri)
        print(f"Uploaded {local_path} -> {uri}")
    return uploaded_uris


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SHA-256 manifest.json for model artifacts and optionally upload to S3."
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/v1.0.0"),
        help="Directory containing loan_pipeline.joblib, feature_order.json, and metrics.json.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1.0.0",
        help="Semantic model version recorded in manifest.json and S3 key prefix.",
    )
    parser.add_argument(
        "--s3-bucket",
        type=str,
        default=None,
        help="Target S3 bucket name (required when --upload is specified).",
    )
    parser.add_argument(
        "--aws-region",
        type=str,
        default="us-east-1",
        help="AWS region for the S3 client (default: us-east-1).",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload artifacts and manifest.json to s3://<s3-bucket>/models/<version>/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.upload and not args.s3_bucket:
        print("Error: --s3-bucket is required when --upload is specified.", file=sys.stderr)
        return 2

    manifest = build_manifest(args.artifact_dir, args.version)
    manifest_path = write_manifest(args.artifact_dir, manifest)

    print(f"Generated {manifest_path} for model_version={args.version}")
    for filename, digest in manifest["files"].items():  # type: ignore[union-attr]
        print(f"  {filename}: {digest}")

    if args.upload:
        upload_to_s3(
            artifact_dir=args.artifact_dir,
            version=args.version,
            bucket=args.s3_bucket,
            aws_region=args.aws_region,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
