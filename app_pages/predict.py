"""Predict page: 19-feature form with sample presets."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model_churn.joblib"


@st.cache_resource
def load_model(mtime: float):
    # mtime keys the cache: retraining writes a new file, which busts the
    # cache so the app (and its presets) follow the fresh artifact.
    return joblib.load(MODEL_PATH)


def presets(artifact: dict) -> dict:
    num = artifact["num_ranges"]
    median = {c: num[c][2] for c in artifact["num_cols"]}
    median["tenure"] = int(median["tenure"])
    median.update(
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
        }
    )
    churn_prone = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 90.0,
        "TotalCharges": 90.0,
    }
    loyal = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 60.0,
        "TotalCharges": 3600.0,
    }
    return {"median": median, "churn_prone": churn_prone, "loyal": loyal}


def apply_preset(name: str, all_presets: dict) -> None:
    for col, val in all_presets[name].items():
        st.session_state[f"form_{col}"] = val
    st.session_state["preset"] = name


if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train.py` first.")
    st.stop()

try:
    artifact = load_model(MODEL_PATH.stat().st_mtime)
except Exception:
    st.error("Model file is unreadable or corrupt. Run `python train.py` to retrain it.")
    st.stop()
all_presets = presets(artifact)

sig = repr(sorted(artifact["num_ranges"].items()))
if "preset" not in st.session_state or st.session_state.get("preset_sig") != sig:
    name = st.session_state.get("preset", "median")
    apply_preset(name if name in all_presets else "median", all_presets)
    st.session_state["preset_sig"] = sig

st.title("Predict churn")
st.write("Fill in the customer profile, then run the model.")

col_a, col_b, col_c = st.columns(3)
with col_a:
    if st.button("Churn-prone sample", key="sample_churn", width="stretch"):
        apply_preset("churn_prone", all_presets)
with col_b:
    if st.button("Loyal sample", key="sample_loyal", width="stretch"):
        apply_preset("loyal", all_presets)
with col_c:
    if st.button("Median sample", key="sample_median", width="stretch"):
        apply_preset("median", all_presets)

with st.form("churn_form"):
    st.subheader("Customer profile")
    inputs = {}
    num_cols = st.columns(len(artifact["num_cols"]))
    for col_widget, col in zip(num_cols, artifact["num_cols"]):
        lo, hi, med = artifact["num_ranges"][col]
        with col_widget:
            if col == "tenure":
                inputs[col] = st.slider(col, int(lo), int(hi), key=f"form_{col}")
            else:
                inputs[col] = st.slider(col, float(lo), float(hi), key=f"form_{col}")
    cat_cols = artifact["cat_cols"]
    for i in range(0, len(cat_cols), 3):
        row = st.columns(3)
        for widget, col in zip(row, cat_cols[i : i + 3]):
            options = artifact["cat_options"][col]
            with widget:
                inputs[col] = st.selectbox(col, options, key=f"form_{col}")
    submitted = st.form_submit_button(
        "Predict", type="primary", width="stretch", key="predict_btn"
    )

if submitted:
    try:
        row = pd.DataFrame([{c: inputs[c] for c in artifact["features"]}])
        proba = float(artifact["pipeline"].predict_proba(row)[0, 1])
    except Exception:
        st.error("Could not score this profile. Run `python train.py` to retrain the model.")
        st.stop()
    threshold = float(artifact["threshold"])
    threshold_recall = float(artifact.get("threshold_recall", threshold))
    calibration = artifact.get("calibration", {})
    is_churn = proba >= threshold
    st.divider()
    st.subheader("Result")
    if is_churn:
        st.error(f"Churn: this customer is likely to leave ({artifact['model_name']}).")
    else:
        st.success(f"No churn: this customer is likely to stay ({artifact['model_name']}).")
    if proba >= threshold_recall:
        st.info("Flagged by the high-recall screen: worth a retention check even when the main call says stay.")
    st.metric("Confidence", f"{(proba if is_churn else 1 - proba):.0%}")
    st.progress(proba, text=f"Churn probability {proba:.0%}")
    st.caption(f"Decision threshold {threshold:.2f}, tuned for max F1 on CV out-of-fold predictions.")
    if calibration:
        st.caption(
            f"Calibrated probability ({calibration.get('method', 'sigmoid')}, "
            f"cv={calibration.get('cv', 5)}); high-recall screen at {threshold_recall:.2f}."
        )
    st.caption("Demo model trained on 2020 IBM Telco data. Treat the score as a hint, not a fact.")
