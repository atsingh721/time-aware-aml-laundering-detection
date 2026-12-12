"""Optional SHAP utilities for trained artifact bundles."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def local_explanation(bundle: dict, raw_frame: pd.DataFrame, model_dir="models", top_n: int = 8):
    """Return local SHAP feature contributions when a compatible explainer exists."""
    path = Path(model_dir) / "dashboard_shap_explainer.joblib"
    if not path.is_file():
        return None
    meta = bundle["metadata"]
    from src.features import make_features
    x = make_features(raw_frame[meta["raw_columns"]], enhanced=meta.get("enhanced", False))
    transformed = bundle["model"].named_steps["preprocess"].transform(x)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    explainer = joblib.load(path)
    values = explainer(transformed)
    vals = np.asarray(values.values)
    if vals.ndim == 3:
        vals = vals[0, :, -1]
    else:
        vals = vals[0]
    try:
        names = bundle["model"].named_steps["preprocess"].get_feature_names_out()
    except Exception:
        names = np.array([f"encoded_feature_{i}" for i in range(len(vals))])
    order = np.argsort(np.abs(vals))[::-1][:top_n]
    return pd.DataFrame({"feature": names[order], "contribution": vals[order]})
