"""Entrypoint: sidebar navigation for the churn app."""

import streamlit as st

st.set_page_config(
    page_title="Telco churn classifier",
    page_icon=":material/call_end:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/predict.py",
            title="Predict",
            icon=":material/edit_note:",
            default=True,
        ),
        st.Page(
            "app_pages/insights.py",
            title="Insights",
            icon=":material/monitoring:",
        ),
    ],
    position="sidebar",
)
st.sidebar.divider()
st.sidebar.markdown(
    "[![GitHub stars](https://img.shields.io/github/stars/rizuku-v2/telco-churn?style=social)]"
    "(https://github.com/rizuku-v2/telco-churn)"
)
st.sidebar.markdown("Built by [Rizki Fadhilah](https://github.com/rizuku-v2)")
page.run()
