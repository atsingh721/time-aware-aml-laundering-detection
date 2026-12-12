"""Optional download of model and generated report artifacts over HTTPS."""
from __future__ import annotations

import hashlib
import os
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse


def ensure_deployment_artifacts(project_dir=".", url: str | None = None, sha256: str | None = None):
    """Keep local artifacts if present; otherwise fetch a configured ZIP bundle.

    Optional AML_ARTIFACT_SHA256 pins the archive. Dataset files are never
    included in, fetched by, or needed for the inference bundle.
    """
    root = Path(project_dir).resolve()
    model_dir = root / "models"
    required = [model_dir / "dashboard_model.joblib", model_dir / "dashboard_metadata.json"]
    if all(p.is_file() for p in required):
        return
    url = url or os.getenv("AML_ARTIFACT_URL")
    if not url:
        raise FileNotFoundError("Prediction model artifacts are not installed. Train locally or configure AML_ARTIFACT_URL in hosting secrets.")
    if urlparse(url).scheme != "https":
        raise ValueError("AML_ARTIFACT_URL must use HTTPS")
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("Install requests to download deployment artifacts") from exc
    response = requests.get(url, timeout=(10, 60), stream=True)
    response.raise_for_status()
    limit = 250 * 1024 * 1024
    size, digest = 0, hashlib.sha256()
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as handle:
        archive = Path(handle.name)
        for chunk in response.iter_content(1024 * 1024):
            size += len(chunk)
            if size > limit:
                archive.unlink(missing_ok=True)
                raise ValueError("Deployment bundle exceeds the 250 MB download limit")
            digest.update(chunk); handle.write(chunk)
    expected = sha256 or os.getenv("AML_ARTIFACT_SHA256")
    if expected and digest.hexdigest().lower() != expected.lower():
        archive.unlink(missing_ok=True)
        raise ValueError("Model bundle SHA-256 does not match AML_ARTIFACT_SHA256")
    try:
        with zipfile.ZipFile(archive) as zf:
            expanded_size = sum(info.file_size for info in zf.infolist())
            if expanded_size > 500 * 1024 * 1024:
                raise ValueError("Expanded deployment bundle exceeds the 500 MB limit")
            for info in zf.infolist():
                target = (root / info.filename).resolve()
                if root not in target.parents and target != root:
                    raise ValueError("Unsafe path in model archive")
            zf.extractall(root)
    finally:
        archive.unlink(missing_ok=True)
    if not all(p.is_file() for p in required):
        raise ValueError("Model archive is missing dashboard inference artifacts")
