"""Insights page: test metrics and training plots."""

from pathlib import Path

import pandas as pd
import streamlit as st

from i18n import t

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "hasil_test.csv"
PLOTS = [
    ("eda_churn.png", "insights_plot_eda"),
    ("perbandingan_model.png", "insights_plot_compare"),
    ("kurva_roc_pr.png", "insights_plot_curves"),
    ("confusion_matrix.png", "insights_plot_cm"),
    ("feature_importance.png", "insights_plot_importance"),
]

st.title(t("insights_title"))
st.write(t("insights_lede"))

if not TEST_CSV.exists():
    st.error(t("insights_metrics_missing"))
    st.stop()

try:
    test_table = pd.read_csv(TEST_CSV, index_col=0)
except Exception:
    st.error(t("insights_metrics_unreadable"))
    st.stop()
st.subheader(t("insights_table"))
st.dataframe(test_table, width="stretch")
st.write(t("insights_note"))

for fname, caption_key in PLOTS:
    path = ROOT / "gambar" / fname
    if not path.exists():
        st.error(t("insights_plot_missing", fname=fname))
        st.stop()

for fname, caption_key in PLOTS:
    st.subheader(t(caption_key))
    try:
        st.image(str(ROOT / "gambar" / fname), width="stretch")
    except Exception:
        st.error(t("insights_plot_unreadable", fname=fname))
