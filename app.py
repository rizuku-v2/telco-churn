"""Entrypoint: sidebar navigation for the churn app."""

import streamlit as st

from i18n import LANG_KEY, LANG_NAMES, LANG_OPTIONS, t

st.set_page_config(
    page_title="Telco churn classifier",
    page_icon=":material/call_end:",
    layout="wide",
)

if LANG_KEY not in st.session_state:
    st.session_state[LANG_KEY] = "en"
_current = st.session_state[LANG_KEY]
if _current not in LANG_OPTIONS:
    _current = "en"
st.sidebar.radio(
    t("lang_label"),
    LANG_OPTIONS,
    index=LANG_OPTIONS.index(_current),
    format_func=lambda code: LANG_NAMES[code],
    key="lang_radio",
)
st.session_state[LANG_KEY] = st.session_state["lang_radio"]

page = st.navigation(
    [
        st.Page(
            "app_pages/about.py",
            title=t("nav_about"),
            icon=":material/badge:",
            default=True,
        ),
        st.Page(
            "app_pages/predict.py",
            title=t("nav_predict"),
            icon=":material/edit_note:",
        ),
        st.Page(
            "app_pages/insights.py",
            title=t("nav_insights"),
            icon=":material/monitoring:",
        ),
        st.Page(
            "app_pages/referensi.py",
            title=t("nav_references"),
            icon=":material/menu_book:",
        ),
    ],
    position="sidebar",
)
st.sidebar.divider()
st.sidebar.markdown(
    "[![GitHub stars](https://img.shields.io/github/stars/rizuku-v2/telco-churn?style=social)]"
    "(https://github.com/rizuku-v2/telco-churn)"
)
st.sidebar.caption(t("sidebar_hint"))
st.sidebar.markdown(t("sidebar_built_by"))
page.run()
