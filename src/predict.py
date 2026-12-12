"""Artifact loading and schema-checked single/batch inference."""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
from src.features import make_features


def load_bundle(model_dir: str | Path = "models", *, dashboard: bool = True) -> dict:
    root = Path(model_dir)
    prefix = "dashboard_" if dashboard else ""
    model_path, meta_path = root / f"{prefix}model.joblib", root / f"{prefix}metadata.json"
    if not model_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("Trained model artifacts are missing. Run `python -m src.train --source <path-to-aml-bz2>` first.")
    return {"model": joblib.load(model_path), "metadata": json.loads(meta_path.read_text())}


def predict_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    columns = bundle["metadata"]["raw_columns"]
    missing = sorted(set(columns) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(columns))
    if missing:
        raise ValueError(f"Prediction input is missing required feature columns: {missing}")
    if extra:
        raise ValueError(f"Prediction input has unsupported columns: {extra}. Remove them or use the provided schema template.")
    x = make_features(frame.loc[:, columns], enhanced=bundle["metadata"].get("enhanced", False))
    prob = bundle["model"].predict_proba(x)[:, 1]
    threshold = float(bundle["metadata"].get("threshold", .5))
    return pd.DataFrame({"laundering_probability": prob, "predicted_class": (prob >= threshold).astype(int),
                         "risk_band": pd.cut(prob, [-.001, .2, .5, 1.001], labels=["Low", "Moderate", "High"]).astype(str)})
