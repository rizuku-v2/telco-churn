"""Shared feature-engineering step for train and serve.

Kept in its own importable module (not inside train.py) so the
FunctionTransformer stored in ``model_churn.joblib`` unpickles in any
process (Streamlit app, tests): pickle resolves this function as
``feature_eng.impute_and_engineer``, not ``__main__``.

All derived columns are computable from the 19 raw form columns, so there
is no target leakage and train/serve stay consistent: the same function
runs inside the pipeline for both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# "Otomatis" = bank transfer / credit card (paperless irrelevant here);
# e-check and mailed check are the manual methods.
AUTO_PAY_METHODS = {"Bank transfer (automatic)", "Credit card (automatic)"}

TENURE_BINS = [-1, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0-6", "7-12", "13-24", "25-48", "49+"]

ENGINEERED_NUM = [
    "AvgCharges",
    "n_addons",
    "fiber_mtm",
    "echeck_mtm",
    "senior_fiber",
    "auto_pay",
    "alone",
]
ENGINEERED_CAT = ["tenure_bucket"]


def tenure_bucket_of(tenure: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(tenure, errors="coerce"),
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    ).astype(object)


def impute_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-fill TotalCharges for tenure=0, then add leak-free features.

    Only blank/NaN TotalCharges on tenure==0 rows become 0 (new customers
    with no bill yet). Any other NaN stays NaN for the downstream
    median imputer. Operates DataFrame-in/DataFrame-out for
    ``FunctionTransformer(validate=False)``.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    fresh = (pd.to_numeric(df["tenure"], errors="coerce") == 0) & df[
        "TotalCharges"
    ].isna()
    df.loc[fresh, "TotalCharges"] = 0.0

    tenure_num = pd.to_numeric(df["tenure"], errors="coerce")
    df["AvgCharges"] = df["TotalCharges"] / np.maximum(tenure_num, 1)
    df["tenure_bucket"] = tenure_bucket_of(df["tenure"])
    df["n_addons"] = sum(
        (df[c].astype(str) == "Yes").astype(int) for c in ADDON_COLS
    )
    df["fiber_mtm"] = (
        (df["InternetService"] == "Fiber optic")
        & (df["Contract"] == "Month-to-month")
    ).astype(int)
    df["echeck_mtm"] = (
        (df["PaymentMethod"] == "Electronic check")
        & (df["Contract"] == "Month-to-month")
    ).astype(int)
    df["senior_fiber"] = (
        (pd.to_numeric(df["SeniorCitizen"], errors="coerce") == 1)
        & (df["InternetService"] == "Fiber optic")
    ).astype(int)
    df["auto_pay"] = df["PaymentMethod"].isin(AUTO_PAY_METHODS).astype(int)
    df["alone"] = (
        (df["Partner"] == "No") & (df["Dependents"] == "No")
    ).astype(int)
    return df
