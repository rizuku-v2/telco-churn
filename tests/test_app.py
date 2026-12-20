"""AppTest suite for the churn app."""

import importlib.util
import re
import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("train", ROOT / "train.py")
train = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = train
_spec.loader.exec_module(train)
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

INSIGHT_CAPTIONS = [
    "Test metrics",
    "Class balance and churn by contract",
    "Model comparison on the test set",
    "ROC and precision-recall curves",
    "Confusion matrix at the tuned threshold",
    "Top features by permutation importance",
]

REFERENCE_SECTIONS = [
    "Design inspirations",
    "Datasets",
    "Background",
    "Project links",
    "Downloads",
]

CHURN_MANUAL = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 90.0,
    "TotalCharges": 90.0,
}


def fmt_size(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} B"
    return f"{nbytes / 1024:.0f} KB"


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


def missing_only(monkey: str):
    orig = Path.exists

    def fake(self):
        if monkey in str(self):
            return False
        return orig(self)

    return patch.object(Path, "exists", fake)


def test_about_is_default():
    at = set_lang(run_app(), "en")
    assert at.header[0].value == "About this project"
    rf = pd.read_csv(ROOT / "hasil_test.csv", index_col=0).loc["Random Forest"]
    expected = {
        "F1": f"{rf['F1']:.3f}",
        "Recall": f"{rf['Recall']:.3f}",
        "ROC-AUC": f"{rf['ROC-AUC']:.3f}",
    }
    assert {m.label: m.value for m in at.metric} == expected


def test_about_banner_author_and_links():
    at = set_lang(run_app(), "en")
    assert len(at.image) >= 1
    blobs = " ".join(m.value for m in at.markdown)
    assert "Rizki Fadhilah" in blobs
    assert "rizuku-v2/telco-churn" in blobs
    assert "telco-churn-v2.streamlit.app" in blobs
    captions = [c.value for c in at.caption]
    assert any("Who built it" in c for c in captions)
    assert at.page_link[0].value == "Enter the app: Predict"
    subs = [s.value for s in at.subheader]
    assert "Author" in subs
    assert "Project" in subs
    assert "Stack" in subs


def test_sidebar_stars_badge_url():
    at = run_app()
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "https://img.shields.io/github/stars/rizuku-v2/telco-churn" in side
    assert "(https://github.com/rizuku-v2/telco-churn)" in side


def test_readme_metrics_match_csv():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    rf = pd.read_csv(ROOT / "hasil_test.csv", index_col=0).loc["Random Forest"]
    for col in ["F1", "Recall", "ROC-AUC"]:
        val = f"{rf[col]:.3f}"
        assert val in text, f"{col} {val} missing from README"
    m = re.search(r"F1\s+([\d.]+),\s*recall\s+([\d.]+).*ROC-AUC\s+([\d.]+)", text)
    assert m is not None
    assert m.group(1) == f"{rf['F1']:.3f}"
    assert m.group(2) == f"{rf['Recall']:.3f}"
    assert m.group(3) == f"{rf['ROC-AUC']:.3f}"


def test_predict_defaults_to_no_churn():
    at = goto(set_lang(run_app(), "en"), PREDICT)
    assert at.button(key="sample_churn")
    submit(at)
    assert len(at.success) == 1
    assert "likely to stay" in at.success[0].value


def test_predict_churn_prone():
    at = goto(set_lang(run_app(), "en"), PREDICT)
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


def test_predict_title_and_threshold_caption():
    at = goto(set_lang(run_app(), "en"), PREDICT)
    assert at.title[0].value == "Predict churn"
    submit(at)
    artifact = joblib.load(ROOT / "model_churn.joblib")
    expected = f"Decision threshold {float(artifact['threshold']):.2f}"
    captions = [c.value for c in at.caption]
    assert any(expected in c for c in captions), captions
    assert any("2020 IBM Telco" in c for c in captions)
    assert len(at.progress) == 1
    assert "Churn probability" in at.progress[0].text
    assert at.metric[0].label == "Confidence"


def test_predict_manual_profile_churns():
    at = goto(set_lang(run_app(), "en"), PREDICT)
    at.slider(key="form_tenure").set_value(CHURN_MANUAL["tenure"])
    at.slider(key="form_MonthlyCharges").set_value(CHURN_MANUAL["MonthlyCharges"])
    at.slider(key="form_TotalCharges").set_value(CHURN_MANUAL["TotalCharges"])
    for col, val in CHURN_MANUAL.items():
        if col in ("tenure", "MonthlyCharges", "TotalCharges"):
            continue
        at.selectbox(key=f"form_{col}").set_value(val)
    submit(at)
    assert len(at.error) == 1
    assert "likely to leave" in at.error[0].value
    assert "Random Forest" in at.error[0].value


def test_predict_has_no_emptyable_fields():
    at = goto(run_app(), PREDICT)
    assert len(at.text_input) == 0
    assert len(at.number_input) == 0
    assert len(at.slider) == 3
    assert len(at.selectbox) == 16
    for s in at.slider:
        assert s.value is not None
    for s in at.selectbox:
        assert s.value is not None and s.value != ""
    submit(at)
    assert len(at.success) + len(at.error) == 1


def test_predict_median_tenure_is_int():
    at = goto(run_app(), PREDICT)
    assert at.slider(key="form_tenure").value == 29
    assert isinstance(at.slider(key="form_tenure").value, int)


def test_predict_slider_bounds_clamp():
    at = goto(run_app(), PREDICT)
    at.slider(key="form_TotalCharges").set_value(-100)
    at.slider(key="form_MonthlyCharges").set_value(1000)
    submit(at)
    assert not at.exception, [e.stack_trace for e in at.exception]
    tc = at.slider(key="form_TotalCharges").value
    mc = at.slider(key="form_MonthlyCharges").value
    assert 18.8 <= tc <= 8684.8
    assert 18.25 <= mc <= 118.75
    assert len(at.success) + len(at.error) == 1
    at2 = goto(run_app(), PREDICT)
    at2.slider(key="form_TotalCharges").set_value(8684.8)
    at2.slider(key="form_MonthlyCharges").set_value(18.25)
    at2.slider(key="form_tenure").set_value(0)
    submit(at2)
    assert at2.slider(key="form_TotalCharges").value == 8684.8
    assert at2.slider(key="form_MonthlyCharges").value == 18.25
    assert at2.slider(key="form_tenure").value == 0
    assert len(at2.success) + len(at2.error) == 1


def test_predict_pipeline_weird_charges():
    artifact = joblib.load(ROOT / "model_churn.joblib")
    pipe = artifact["pipeline"]
    feats = artifact["features"]
    base = dict(CHURN_MANUAL)
    for tc in (0, -100, 1_000_000.0):
        row = dict(base)
        row["TotalCharges"] = tc
        proba = float(pipe.predict_proba(pd.DataFrame([{c: row[c] for c in feats}]))[0, 1])
        assert 0.0 <= proba <= 1.0
    for mc in (0, -50.0, 1000.0):
        row = dict(base)
        row["MonthlyCharges"] = mc
        proba = float(pipe.predict_proba(pd.DataFrame([{c: row[c] for c in feats}]))[0, 1])
        assert 0.0 <= proba <= 1.0


def test_predict_missing_model_friendly_error():
    with missing_only("model_churn.joblib"):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        at.sidebar.radio(key="lang_radio").set_value("en").run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        at.switch_page(PREDICT)
        at.run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        assert len(at.error) == 1
        assert "Model file not found" in at.error[0].value
        assert "python train.py" in at.error[0].value


def test_about_missing_csv_friendly_error():
    with missing_only("hasil_test.csv"):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        at.sidebar.radio(key="lang_radio").set_value("en").run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        assert at.header[0].value == "About this project"
        assert len(at.error) == 1
        assert "Metrics file not found" in at.error[0].value


def test_insights_loads():
    at = goto(run_app(), INSIGHTS)
    assert len(at.dataframe) >= 1
    assert len(at.image) == 5


def test_insights_table_and_captions():
    at = goto(set_lang(run_app(), "en"), INSIGHTS)
    assert at.title[0].value == "Insights"
    assert [s.value for s in at.subheader] == INSIGHT_CAPTIONS
    assert len(at.image) == 5
    expected = pd.read_csv(ROOT / "hasil_test.csv", index_col=0)
    pd.testing.assert_frame_equal(at.dataframe[0].value, expected)


def test_insights_missing_csv_friendly_error():
    with missing_only("hasil_test.csv"):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        at.sidebar.radio(key="lang_radio").set_value("en").run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        at.switch_page(INSIGHTS)
        at.run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        assert len(at.error) == 1
        assert "Metrics file not found" in at.error[0].value


def test_insights_missing_plot_friendly_error():
    with missing_only("eda_churn.png"):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        at.sidebar.radio(key="lang_radio").set_value("en").run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        at.switch_page(INSIGHTS)
        at.run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        assert len(at.error) == 1
        assert "Plot eda_churn.png not found" in at.error[0].value


def test_references_downloads():
    at = goto(set_lang(run_app(), "en"), REFERENSI)
    assert at.header[0].value == "References"
    existing = [f for f in DOWNLOAD_FILES if (ROOT / f).exists()]
    assert len(at.download_button) == len(existing)
    labels = [b.label for b in at.download_button]
    for fname in existing:
        size = (ROOT / fname).stat().st_size
        assert f"{fname} ({fmt_size(size)})" in labels
    assert not any(label.endswith("(0 KB)") for label in labels)


def test_references_sections():
    at = goto(set_lang(run_app(), "en"), REFERENSI)
    assert [s.value for s in at.subheader] == REFERENCE_SECTIONS
    captions = [c.value for c in at.caption]
    assert any("What this app learned from" in c for c in captions)
    assert any("No signup needed" in c for c in captions)
    blobs = " ".join(m.value for m in at.markdown)
    assert "blastchar/telco-customer-churn" in blobs
    assert "anesriad/Telco-Customer-Churn-ML" in blobs
    assert "rizuku-v2/telco-churn" in blobs


def test_references_missing_file_shows_missing():
    with missing_only("hasil_tuning.csv"):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        at.sidebar.radio(key="lang_radio").set_value("en").run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        at.switch_page(REFERENSI)
        at.run()
        assert not at.exception, [e.stack_trace for e in at.exception]
        captions = [c.value for c in at.caption]
        assert any("hasil_tuning.csv (missing)" in c for c in captions)
        labels = [b.label for b in at.download_button]
        assert not any("hasil_tuning.csv" in label for label in labels)
        assert len(at.download_button) == len(DOWNLOAD_FILES) - 1


def test_train_rejects_missing_columns(tmp_path, monkeypatch):
    bad = pd.read_csv(ROOT / "Telco-Customer-Churn.csv").drop(columns=["Churn"])
    p = tmp_path / "Telco-Customer-Churn.csv"
    bad.to_csv(p, index=False)
    monkeypatch.setattr(train, "CSV_PATH", p)
    with pytest.raises(SystemExit, match="missing columns"):
        train.load_data()


def test_train_rejects_empty_csv(tmp_path, monkeypatch):
    p = tmp_path / "Telco-Customer-Churn.csv"
    p.write_text("")
    monkeypatch.setattr(train, "CSV_PATH", p)
    with pytest.raises(SystemExit, match="parse|no data rows"):
        train.load_data()


def test_train_lr_grid_matches_installed_api():
    pipe = train.build_pipeline(LogisticRegression(max_iter=1000), ["Contract"])
    valid = pipe.named_steps["model"].get_params()
    for key in train.lr_grid():
        assert key.split("__", 1)[1] in valid


# ---------------------------------------------------------------------------
# Bahasa Indonesia coverage. The app default is Indonesian; the English tests
# above pin "en" explicitly (TEST-CHANGE-DEFAULT), these assert real "id" UI.
# Language is switched through the real sidebar radio, the same widget a
# user clicks: radio set_value + run (verified working on app + all pages).
# ---------------------------------------------------------------------------

ABOUT = str(ROOT / "app_pages" / "about.py")


def set_lang(at: AppTest, lang: str):
    at.sidebar.radio(key="lang_radio").set_value(lang).run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    return at


def ui_blob(at: AppTest) -> str:
    parts = []
    parts += [el.value for el in at.title]
    parts += [el.value for el in at.header]
    parts += [el.value for el in at.subheader]
    parts += [el.value for el in at.caption]
    parts += [el.value for el in at.markdown]
    parts += [el.value for el in at.success]
    parts += [el.value for el in at.error]
    parts += [el.value for el in at.info]
    parts += [m.label for m in at.metric]
    parts += [b.label for b in at.button]
    parts += [p.text for p in at.progress]
    parts += [s.value for s in at.page_link]
    return "\n".join(parts)


def test_id_each_page_renders():
    for page in (ABOUT, PREDICT, INSIGHTS, REFERENSI):
        at = run_app()
        set_lang(at, "id")
        goto(at, page)


def test_id_about_strings():
    at = run_app()
    set_lang(at, "id")
    assert at.header[0].value == "Tentang proyek ini"
    assert at.page_link[0].value == "Masuk ke aplikasi: Prediksi"
    blob = ui_blob(at)
    assert "Siapa pembuatnya" in blob
    assert "Penulis" in [s.value for s in at.subheader]
    assert "About this project" not in blob
    assert "Who built it" not in blob
    assert "Enter the app: Predict" not in blob


def test_id_predict_strings_and_submit():
    at = goto(set_lang(run_app(), "id"), PREDICT)
    assert at.title[0].value == "Prediksi churn"
    assert [b.label for b in at.button if b.key == "predict_btn"] == ["Prediksi"]
    submit(at)
    assert len(at.success) == 1
    assert "kemungkinan bertahan" in at.success[0].value
    assert at.metric[0].label == "Keyakinan"
    assert "Probabilitas churn" in at.progress[0].text
    blob = ui_blob(at)
    assert "Profil pelanggan" in blob
    assert "Contoh rawan churn" in blob
    assert "likely to stay" not in blob
    assert "likely to leave" not in blob
    assert "Confidence" not in blob
    assert "Churn probability" not in blob
    assert "Decision threshold" not in blob
    assert "Predict churn" not in blob
    assert "Customer profile" not in blob


def test_id_predict_churn_prone():
    at = goto(set_lang(run_app(), "id"), PREDICT)
    at.button(key="sample_churn").click().run()
    assert not at.exception, [e.stack_trace for e in at.exception]
    submit(at)
    assert len(at.error) == 1
    assert "kemungkinan akan berhenti" in at.error[0].value
    assert "likely to leave" not in at.error[0].value


def test_id_insights_strings():
    at = goto(set_lang(run_app(), "id"), INSIGHTS)
    assert at.title[0].value == "Wawasan"
    subs = [s.value for s in at.subheader]
    assert "Metrik uji" in subs
    assert "Keseimbangan kelas dan churn per kontrak" in subs
    blob = ui_blob(at)
    assert "Insights" not in subs
    assert "Test metrics" not in blob
    assert "Class balance and churn by contract" not in blob


def test_id_references_strings():
    at = goto(set_lang(run_app(), "id"), REFERENSI)
    assert at.header[0].value == "Referensi"
    subs = [s.value for s in at.subheader]
    assert "Inspirasi desain" in subs
    assert "Unduhan" in subs
    blob = ui_blob(at)
    assert "Tanpa perlu daftar" in blob
    assert "Design inspirations" not in blob
    assert "What this app learned from" not in blob
    assert "No signup needed" not in blob
    assert "(missing)" not in blob


def test_id_toggle_stable():
    at = run_app()
    set_lang(at, "id")
    goto(at, PREDICT)
    assert at.title[0].value == "Prediksi churn"
    set_lang(at, "en")
    assert at.title[0].value == "Predict churn"
    blob_en = ui_blob(at)
    assert "likely to stay" in blob_en or "Customer profile" in blob_en
    set_lang(at, "id")
    goto(at, INSIGHTS)
    assert at.title[0].value == "Wawasan"
    goto(at, REFERENSI)
    assert at.header[0].value == "Referensi"
    submit(goto(at, PREDICT))
    assert len(at.success) + len(at.error) == 1


def test_id_predict_submit_single_outcome():
    at = goto(set_lang(run_app(), "id"), PREDICT)
    submit(at)
    assert len(at.success) + len(at.error) == 1


def test_default_lang_is_indonesian():
    at = run_app()
    assert at.sidebar.radio(key="lang_radio").value == "id"
    assert at.header[0].value == "Tentang proyek ini"
    assert at.page_link[0].value == "Masuk ke aplikasi: Prediksi"
    blob = ui_blob(at)
    assert "Siapa pembuatnya" in blob
    assert "About this project" not in blob
    assert "Enter the app: Predict" not in blob


def test_default_indonesian_each_page_renders():
    for page, title in ((PREDICT, "Prediksi churn"), (INSIGHTS, "Wawasan")):
        at = goto(run_app(), page)
        assert at.title[0].value == title
    at = goto(run_app(), REFERENSI)
    assert at.header[0].value == "Referensi"
    blob = ui_blob(at)
    assert "Unduhan" in blob
    assert "Downloads" not in blob


def test_favicon_svg_exists():
    fav = ROOT / "gambar" / "favicon.svg"
    assert fav.exists()
    text = fav.read_text(encoding="utf-8")
    assert "<svg" in text
    assert "stroke" in text
