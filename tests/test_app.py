"""AppTest suite for the churn app."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PREDICT = str(ROOT / "app_pages" / "predict.py")
INSIGHTS = str(ROOT / "app_pages" / "insights.py")
REFERENSI = str(ROOT / "app_pages" / "referensi.py")

DOWNLOAD_FILES = [
    "Telco-Customer-Churn.csv",
    "model_churn.joblib",
    "hasil_cv_baseline.csv",
    "hasil_tuning.csv",
    "hasil_test.csv",
]


def run_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    return at


def goto(at: AppTest, page: str):
    at.switch_page(page)
    at.run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    return at


def submit(at: AppTest):
    at.button(key="predict_btn").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    return at


def test_about_is_default():
    at = run_app()
    assert at.header[0].value == "About this project"
    rf = pd.read_csv(ROOT / "hasil_test.csv", index_col=0).loc["Random Forest"]
    expected = {
        "F1": f"{rf['F1']:.3f}",
        "Recall": f"{rf['Recall']:.3f}",
        "ROC-AUC": f"{rf['ROC-AUC']:.3f}",
    }
    assert {m.label: m.value for m in at.metric} == expected


def test_predict_defaults_to_no_churn():
    at = goto(run_app(), PREDICT)
    assert at.button(key="sample_churn")
    submit(at)
    assert len(at.success) == 1
    assert "likely to stay" in at.success[0].value


def test_predict_churn_prone():
    at = goto(run_app(), PREDICT)
    at.button(key="sample_churn").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    submit(at)
    assert len(at.error) == 1
    assert "likely to leave" in at.error[0].value


def test_predict_loyal_stays():
    at = goto(run_app(), PREDICT)
    at.button(key="sample_loyal").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    submit(at)
    assert len(at.success) == 1


def test_insights_loads():
    at = goto(run_app(), INSIGHTS)
    assert len(at.dataframe) >= 1
    assert len(at.image) == 5


def test_references_downloads():
    at = goto(run_app(), REFERENSI)
    assert at.header[0].value == "References"
    existing = [f for f in DOWNLOAD_FILES if (ROOT / f).exists()]
    assert len(at.download_button) == len(existing)
    labels = [b.label for b in at.download_button]
    for fname in existing:
        size_kb = (ROOT / fname).stat().st_size / 1024
        assert f"{fname} ({size_kb:.0f} KB)" in labels
