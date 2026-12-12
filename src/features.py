"""Leakage-safe feature construction for synthetic AML transfers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "IsLaundering"
EXCLUDED = {TARGET, "_source_row", "TransactionID"}
HISTORY_COLUMNS = {"source_prior_count", "source_prior_avg_paid", "destination_prior_count"}


def make_features(frame: pd.DataFrame, *, enhanced: bool = False) -> pd.DataFrame:
    """Create transaction-time inputs; history fields are already shifted in order."""
    x = frame.drop(columns=[c for c in EXCLUDED if c in frame], errors="ignore").copy()
    ts = pd.to_datetime(x.pop("Timestamp"), errors="coerce") if "Timestamp" in x else None
    if ts is not None:
        x["event_hour"] = ts.dt.hour.astype("float32")
        x["event_minute"] = ts.dt.minute.astype("float32")
        x["event_day_of_month"] = ts.dt.day.astype("float32")
        x["event_day_of_week"] = ts.dt.dayofweek.astype("float32")
    numeric_cols = [c for c in ["AmountReceived", "AmountPaid"] if c in x]
    for col in numeric_cols:
        x[col] = pd.to_numeric(x[col], errors="coerce").clip(lower=0)
        x[f"log_{col}"] = np.log1p(x[col])
    if {"ReceivingCurrency", "PaymentCurrency"}.issubset(x.columns):
        same = (x["ReceivingCurrency"].astype("string") == x["PaymentCurrency"].astype("string")).fillna(False)
        x["same_currency"] = same.astype("int8")
        if {"AmountReceived", "AmountPaid"}.issubset(x.columns):
            ratio = pd.to_numeric(x["AmountReceived"], errors="coerce") / pd.to_numeric(x["AmountPaid"], errors="coerce").replace(0, np.nan)
            x["same_currency_amount_ratio"] = ratio.where(same)
    if {"FromBank", "FromAccount", "ToBank", "ToAccount"}.issubset(x.columns):
        same_bank = (x["FromBank"].astype("string") == x["ToBank"].astype("string")).fillna(False)
        same_account = (x["FromAccount"].astype("string") == x["ToAccount"].astype("string")).fillna(False)
        x["same_account_transfer"] = (same_bank & same_account).astype("int8")
    if not enhanced:
        x = x.drop(columns=[c for c in HISTORY_COLUMNS if c in x], errors="ignore")
    else:
        absent = HISTORY_COLUMNS - set(x.columns)
        if absent:
            raise ValueError(f"Enhanced AML features require prepared prior-only fields: {sorted(absent)}")
    return x.replace([np.inf, -np.inf], np.nan)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = list(X.select_dtypes(include=["object", "category", "bool", "string"]).columns)
    numeric = [c for c in X.columns if c not in categorical]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler(with_mean=False))])
    cat_pipe = Pipeline([("to_string", FunctionTransformer(_stringify_categories, feature_names_out="one-to-one")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=30,
                                                  max_categories=100, sparse_output=True, dtype=np.float32))])
    return ColumnTransformer([("numeric", num_pipe, numeric), ("categorical", cat_pipe, categorical)],
                             remainder="drop", sparse_threshold=1.0, verbose_feature_names_out=False)


def _stringify_categories(values):
    return pd.DataFrame(values).astype("string").fillna("<missing>").astype(str).to_numpy()
