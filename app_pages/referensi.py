"""References page: design inspirations, dataset attribution, file downloads."""

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent


def fmt_size(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} B"
    return f"{nbytes / 1024:.0f} KB"


FILES = [
    ("Training data", [
        ("Telco-Customer-Churn.csv", "text/csv"),
    ]),
    ("Model", [
        ("model_churn.joblib", "application/octet-stream"),
    ]),
    ("Metrics", [
        ("hasil_cv_baseline.csv", "text/csv"),
        ("hasil_tuning.csv", "text/csv"),
        ("hasil_test.csv", "text/csv"),
    ]),
]

st.header("References", icon=":material/menu_book:")
st.caption("What this app learned from, what it runs on, and what you can take home.")

with st.container(border=True):
    st.subheader("Design inspirations", icon=":material/palette:")
    st.markdown(
        "The look of this app borrows from these Streamlit apps, studied as references:\n\n"
        "- [Data science at SWAST handover dashboard]"
        "(https://data-science-at-swast-handover-poc-handover-yfa2kz.streamlit.app/): "
        "wide KPI dashboard with metric cards and a chart grid. This is where the Insights "
        "page layout comes from.\n"
        "- [Snow table catalog](https://snow-table-catalog.streamlit.app/): "
        "immersive wide browsing with tables up front. Informed the metrics table presentation.\n"
        "- [Streamlit cheat sheet](https://cheat-sheet.streamlit.app/) by daniellewisdl: "
        "widget patterns. The sample buttons and the prediction form follow its examples.\n"
        "- [streamlit-extras gallery](https://extras.streamlit.app/): "
        "metric card and layout styling ideas.\n"
        "- [prettymapp](https://prettymapp.streamlit.app/): "
        "dark poster style. The social preview image follows the same spirit."
    )

with st.container(border=True):
    st.subheader("Datasets", icon=":material/database:")
    st.markdown(
        "- [IBM Telco customer churn on Kaggle]"
        "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn): "
        "7,043 rows and 21 columns. `customerID` is dropped, `TotalCharges` is coerced "
        "to numeric, and the target is the `Churn` flag."
    )

with st.container(border=True):
    st.subheader("Background", icon=":material/history_edu:")
    st.markdown(
        "Inspired by [anesriad/Telco-Customer-Churn-ML]"
        "(https://github.com/anesriad/Telco-Customer-Churn-ML). "
        "Rebuilt from scratch, no code copied. That project ships FastAPI and MLflow; "
        "this one ships Streamlit."
    )

with st.container(border=True):
    st.subheader("Project links", icon=":material/link:")
    st.markdown(
        "- Repo: [rizuku-v2/telco-churn](https://github.com/rizuku-v2/telco-churn)\n"
        "- Live demo: [telco-churn-v2.streamlit.app](https://telco-churn-v2.streamlit.app/)\n"
        "- Author: [Rizki Fadhilah](https://github.com/rizuku-v2)"
    )

with st.container(border=True):
    st.subheader("Downloads", icon=":material/download:")
    st.caption("The dataset, the trained model, and every metrics table. No signup needed.")
    for group, files in FILES:
        st.write(group)
        cols = st.columns(2)
        for i, (fname, mime) in enumerate(files):
            path = ROOT / fname
            if not path.exists():
                cols[i % 2].caption(f"{fname} (missing)")
                continue
            try:
                data = path.read_bytes()
            except Exception:
                cols[i % 2].caption(f"{fname} (missing)")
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
