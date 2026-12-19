"""AppTest suite for the churn app."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def run_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    return at


def submit(at: AppTest):
    at.button(key="predict_btn").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    return at


def test_predict_defaults_to_no_churn():
    at = run_app()
    assert at.button(key="sample_churn")
    submit(at)
    assert len(at.success) == 1
    assert "likely to stay" in at.success[0].value


def test_predict_churn_prone():
    at = run_app()
    at.button(key="sample_churn").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    submit(at)
    assert len(at.error) == 1
    assert "likely to leave" in at.error[0].value


def test_predict_loyal_stays():
    at = run_app()
    at.button(key="sample_loyal").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    submit(at)
    assert len(at.success) == 1


def test_insights_loads():
    at = run_app()
    at.switch_page(str(ROOT / "app_pages" / "insights.py"))
    at.run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    assert len(at.dataframe) >= 1
    assert len(at.image) == 5
