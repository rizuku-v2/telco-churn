"""Insights page: test metrics and training plots."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "hasil_test.csv"
PLOTS = [
    ("eda_churn.png", "Class balance and churn by contract"),
    ("perbandingan_model.png", "Model comparison on the test set"),
    ("kurva_roc_pr.png", "ROC and precision-recall curves"),
    ("confusion_matrix.png", "Confusion matrix at the tuned threshold"),
    ("feature_importance.png", "Top features by permutation importance"),
]

st.title("Insights")
st.write("How the models scored on held-out customers.")

if not TEST_CSV.exists():
    st.error("Metrics file not found. Run `python train.py` first.")
    st.stop()

try:
    test_table = pd.read_csv(TEST_CSV, index_col=0)
except Exception:
    st.error("Metrics file is unreadable. Run `python train.py` first.")
    st.stop()
st.subheader("Test metrics")
st.dataframe(test_table, width="stretch")
st.write(
    "Random Forest won on F1, the metric tuning optimized. "
    "Gradient Boosting ranks slightly better on ROC-AUC but recalls less churn, "
    "so it catches fewer leavers at the default cutoff."
)

for fname, caption in PLOTS:
    path = ROOT / "gambar" / fname
    if not path.exists():
        st.error(f"Plot {fname} not found. Run `python train.py` first.")
        st.stop()

for fname, caption in PLOTS:
    st.subheader(caption)
    try:
        st.image(str(ROOT / "gambar" / fname), width="stretch")
    except Exception:
        st.error(f"Plot {fname} is unreadable. Run `python train.py` first.")
