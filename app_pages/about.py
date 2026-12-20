"""About page: author attribution and project identity (landing page)."""

from pathlib import Path

import pandas as pd
import streamlit as st

from i18n import t

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "hasil_test.csv"

_banner = ROOT / "social-preview.png"
if _banner.exists():
    st.image(str(_banner))
else:
    st.error(t("about_banner_missing"))
    st.stop()
st.header(t("about_header"), icon=":material/badge:")
st.caption(t("about_caption"))

with st.container(border=True):
    st.subheader(t("about_author"), icon=":material/person:")
    st.markdown(t("about_author_body"))

with st.container(border=True):
    st.subheader(t("about_project"), icon=":material/description:")
    st.markdown(t("about_project_body"))
    if not TEST_CSV.exists():
        st.error(t("about_metrics_missing"))
        st.stop()
    try:
        rf = pd.read_csv(TEST_CSV, index_col=0).loc["Random Forest"]
    except Exception:
        st.error(t("about_metrics_unreadable"))
        st.stop()
    k1, k2, k3 = st.columns(3)
    k1.metric("F1", f"{rf['F1']:.3f}")
    k2.metric("Recall", f"{rf['Recall']:.3f}")
    k3.metric("ROC-AUC", f"{rf['ROC-AUC']:.3f}")

with st.container(border=True):
    st.subheader(t("about_stack"), icon=":material/layers:")
    st.markdown(t("about_stack_body"))

st.page_link("app_pages/predict.py", label=t("about_enter"), icon=":material/edit_note:")
