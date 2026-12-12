"""Build a compact model-and-results ZIP for external hosting storage."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile


def package(project_dir=".", output="deployment_bundle.zip"):
    root = Path(project_dir).resolve()
    files = [root / "models" / "dashboard_model.joblib", root / "models" / "dashboard_metadata.json"]
    shap_explainer = root / "models" / "dashboard_shap_explainer.joblib"
    if shap_explainer.is_file():
        files.append(shap_explainer)
    preview = root / "outputs" / "deployment_preview.parquet"
    if preview.is_file():
        files.append(preview)
    for folder in ["outputs/metrics", "outputs/figures", "outputs/reports"]:
        files.extend(p for p in (root / folder).glob("*") if p.is_file())
    missing = [p.relative_to(root).as_posix() for p in files[:2] if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trained dashboard artifact(s): {missing}. Train using the official dataset first.")
    output_path = Path(output)
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return output_path, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output", default="deployment_bundle.zip")
    args = parser.parse_args()
    path, digest = package(args.project_dir, args.output)
    print(f"Created {path} (SHA-256: {digest})")


if __name__ == "__main__":
    main()
