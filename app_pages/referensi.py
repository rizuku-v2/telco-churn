"""References page: design inspirations, dataset attribution, file downloads."""

from pathlib import Path

import streamlit as st

from i18n import t

ROOT = Path(__file__).resolve().parent.parent


def fmt_size(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} B"
    return f"{nbytes / 1024:.0f} KB"


FILES = [
    ("ref_group_data", [
        ("Telco-Customer-Churn.csv", "text/csv"),
    ]),
    ("ref_group_model", [
        ("model_churn.joblib", "application/octet-stream"),
    ]),
    ("ref_group_metrics", [
        ("hasil_cv_baseline.csv", "text/csv"),
        ("hasil_tuning.csv", "text/csv"),
        ("hasil_test.csv", "text/csv"),
    ]),
]

st.header(t("ref_header"), icon=":material/menu_book:")
st.caption(t("ref_caption"))

with st.container(border=True):
    st.subheader(t("ref_design"), icon=":material/palette:")
    st.markdown(t("ref_design_body"))

with st.container(border=True):
    st.subheader(t("ref_datasets"), icon=":material/database:")
    st.markdown(t("ref_datasets_body"))

with st.container(border=True):
    st.subheader(t("ref_background"), icon=":material/history_edu:")
    st.markdown(t("ref_background_body"))

with st.container(border=True):
    st.subheader(t("ref_links"), icon=":material/link:")
    st.markdown(t("ref_links_body"))

with st.container(border=True):
    st.subheader(t("ref_downloads"), icon=":material/download:")
    st.caption(t("ref_downloads_caption"))
    for group_key, files in FILES:
        st.write(t(group_key))
        cols = st.columns(2)
        for i, (fname, mime) in enumerate(files):
            path = ROOT / fname
            if not path.exists():
                cols[i % 2].caption(t("ref_missing", fname=fname))
                continue
            try:
                data = path.read_bytes()
            except Exception:
                cols[i % 2].caption(t("ref_missing", fname=fname))
                continue
            cols[i % 2].download_button(
                f"{fname} ({fmt_size(len(data))})",
                data,
                file_name=fname,
                mime=mime,
                icon=":material/download:",
                key=f"dl_{fname}",
                width="stretch",
            )
