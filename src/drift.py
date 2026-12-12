"""Feature and label distribution drift measures; drift is not concept drift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


def population_stability_index(reference, current, bins: int = 10) -> float:
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if not len(ref) or not len(cur):
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6
    return float(np.sum((c - r) * np.log((c + eps) / (r + eps))))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features: list[str], max_categories: int = 100) -> pd.DataFrame:
    rows = []
    for col in features:
        if col not in reference or col not in current:
            continue
        a, b = reference[col], current[col]
        if pd.api.types.is_numeric_dtype(a):
            av = pd.to_numeric(a, errors="coerce")
            bv = pd.to_numeric(b, errors="coerce")
            av, bv = av[np.isfinite(av)], bv[np.isfinite(bv)]
            stat, p = ks_2samp(av, bv) if len(av) and len(bv) else (np.nan, np.nan)
            rows.append({"feature": col, "type": "numeric", "psi": population_stability_index(av, bv), "statistic": float(stat), "p_value": float(p)})
        else:
            ac, bc = a.astype("string").fillna("<missing>"), b.astype("string").fillna("<missing>")
            common = set(ac.value_counts().head(max_categories).index) | set(bc.value_counts().head(max_categories).index)
            table = pd.DataFrame({"reference": ac.where(ac.isin(common), "<other>").value_counts(), "current": bc.where(bc.isin(common), "<other>").value_counts()}).fillna(0)
            if table.shape[0] > 1 and table.values.sum():
                stat, p = chi2_contingency(table.to_numpy(dtype=float))[0:2]
            else:
                stat, p = np.nan, np.nan
            rows.append({"feature": col, "type": "categorical", "psi": np.nan, "statistic": float(stat), "p_value": float(p)})
    return pd.DataFrame(rows)


def label_rate_change(reference_y, current_y) -> dict:
    a, b = np.asarray(reference_y, dtype=int), np.asarray(current_y, dtype=int)
    return {"reference_positive_rate": float(a.mean()) if len(a) else None,
            "current_positive_rate": float(b.mean()) if len(b) else None,
            "difference": float(b.mean() - a.mean()) if len(a) and len(b) else None}
