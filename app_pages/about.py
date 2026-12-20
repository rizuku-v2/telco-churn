"""About page: author attribution and project identity (landing page)."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "hasil_test.csv"

_banner = ROOT / "social-preview.png"
if _banner.exists():
    st.image(str(_banner))
else:
    st.error("Banner social-preview.png not found. Run `python buat_social.py` first.")
st.header("About this project", icon=":material/badge:")
st.caption("Who built it, what it does, and how well it scores.")

with st.container(border=True):
    st.subheader("Author", icon=":material/person:")
    st.markdown(
        "Built by [Rizki Fadhilah](https://github.com/rizuku-v2). "
        "Code lives at [rizuku-v2/telco-churn](https://github.com/rizuku-v2/telco-churn), "
        "running live at [telco-churn-v2.streamlit.app](https://telco-churn-v2.streamlit.app/)."
    )

with st.container(border=True):
    st.subheader("Project", icon=":material/description:")
    st.markdown(
        "Telco churn classifier that predicts which telecom customers are likely to leave, "
        "from contract, billing, and usage data. A tuned Random Forest scores each profile, "
        "and the app wraps it in four pages: this About landing, a Predict form with sample "
        "profiles, an Insights page with test metrics and training plots, and a References "
        "page with attribution and downloads."
    )
    if not TEST_CSV.exists():
        st.error("Metrics file not found. Run `python train.py` first.")
        st.stop()
    try:
        rf = pd.read_csv(TEST_CSV, index_col=0).loc["Random Forest"]
    except Exception:
        st.error("Metrics file is unreadable. Run `python train.py` first.")
        st.stop()
    k1, k2, k3 = st.columns(3)
    k1.metric("F1", f"{rf['F1']:.3f}")
    k2.metric("Recall", f"{rf['Recall']:.3f}")
    k3.metric("ROC-AUC", f"{rf['ROC-AUC']:.3f}")

with st.container(border=True):
    st.subheader("Stack", icon=":material/layers:")
    st.markdown("Python, scikit-learn, Streamlit, pandas, matplotlib, joblib.")

st.page_link("app_pages/predict.py", label="Enter the app: Predict", icon=":material/edit_note:")
