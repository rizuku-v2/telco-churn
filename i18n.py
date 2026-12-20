"""Bilingual strings for the churn app (Indonesian/English).

Default language is Indonesian; English stays one click away in the sidebar.
Pages read the active language from ``st.session_state[LANG_KEY]`` via ``t()``.
Machine-learning terms (F1, ROC-AUC, precision, recall) stay in English in
both languages, as is standard in Indonesian ML writing.
"""

import streamlit as st

LANG_KEY = "lang"

LANG_OPTIONS = ("en", "id")

LANG_NAMES = {"en": "English", "id": "Indonesia"}

STRINGS = {
    "en": {
        # App shell
        "lang_label": "Language",
        "nav_about": "About",
        "nav_predict": "Predict",
        "nav_insights": "Insights",
        "nav_references": "References",
        "sidebar_hint": "Demo model on 2020 data; a hint, not a decision.",
        "sidebar_built_by": "Built by [Rizki Fadhilah](https://github.com/rizuku-v2)",
        # About page
        "about_header": "About this project",
        "about_caption": "Who built it, what it does, and how well it scores.",
        "about_banner_missing": "Banner social-preview.png not found. Run `python buat_social.py` first.",
        "about_author": "Author",
        "about_author_body": (
            "Built by [Rizki Fadhilah](https://github.com/rizuku-v2). "
            "Code lives at [rizuku-v2/telco-churn](https://github.com/rizuku-v2/telco-churn), "
            "running live at [telco-churn-v2.streamlit.app](https://telco-churn-v2.streamlit.app/)."
        ),
        "about_project": "Project",
        "about_project_body": (
            "Telco churn classifier that predicts which telecom customers are likely to leave, "
            "from contract, billing, and usage data. A tuned Random Forest scores each profile, "
            "and the app wraps it in four pages: this About landing, a Predict form with sample "
            "profiles, an Insights page with test metrics and training plots, and a References "
            "page with attribution and downloads."
        ),
        "about_metrics_missing": "Metrics file not found. Run `python train.py` first.",
        "about_metrics_unreadable": "Metrics file is unreadable. Run `python train.py` first.",
        "about_stack": "Stack",
        "about_stack_body": "Python, scikit-learn, Streamlit, pandas, matplotlib, joblib.",
        "about_enter": "Enter the app: Predict",
        # Predict page
        "predict_model_missing": "Model file not found. Run `python train.py` first.",
        "predict_model_unreadable": "Model file is unreadable or corrupt. Run `python train.py` to retrain it.",
        "predict_title": "Predict churn",
        "predict_lede": "Fill in the customer profile, then run the model.",
        "predict_sample_churn": "Churn-prone sample",
        "predict_sample_loyal": "Loyal sample",
        "predict_sample_median": "Median sample",
        "predict_form_title": "Customer profile",
        "predict_submit": "Predict",
        "predict_score_error": "Could not score this profile. Run `python train.py` to retrain the model.",
        "predict_result": "Result",
        "predict_churn": "Churn: this customer is likely to leave ({model}).",
        "predict_stay": "No churn: this customer is likely to stay ({model}).",
        "predict_high_recall": (
            "Flagged by the high-recall screen: worth a retention check "
            "even when the main call says stay."
        ),
        "predict_confidence": "Confidence",
        "predict_proba_text": "Churn probability {proba}",
        "predict_threshold": "Decision threshold {threshold}, tuned for max F1 on CV out-of-fold predictions.",
        "predict_calibrated": "Calibrated probability ({method}, cv={cv}); high-recall screen at {screen}.",
        "predict_hint": "Demo model trained on 2020 IBM Telco data. Treat the score as a hint, not a fact.",
        # Insights page
        "insights_title": "Insights",
        "insights_lede": "How the models scored on held-out customers.",
        "insights_metrics_missing": "Metrics file not found. Run `python train.py` first.",
        "insights_metrics_unreadable": "Metrics file is unreadable. Run `python train.py` first.",
        "insights_table": "Test metrics",
        "insights_note": (
            "Random Forest won on F1, the metric tuning optimized. "
            "Gradient Boosting ranks slightly better on ROC-AUC but recalls less churn, "
            "so it catches fewer leavers at the default cutoff."
        ),
        "insights_plot_eda": "Class balance and churn by contract",
        "insights_plot_compare": "Model comparison on the test set",
        "insights_plot_curves": "ROC and precision-recall curves",
        "insights_plot_cm": "Confusion matrix at the tuned threshold",
        "insights_plot_importance": "Top features by permutation importance",
        "insights_plot_missing": "Plot {fname} not found. Run `python train.py` first.",
        "insights_plot_unreadable": "Plot {fname} is unreadable. Run `python train.py` first.",
        # References page
        "ref_header": "References",
        "ref_caption": "What this app learned from, what it runs on, and what you can take home.",
        "ref_design": "Design inspirations",
        "ref_design_body": (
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
        ),
        "ref_datasets": "Datasets",
        "ref_datasets_body": (
            "- [IBM Telco customer churn on Kaggle]"
            "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn): "
            "7,043 rows and 21 columns. `customerID` is dropped, `TotalCharges` is coerced "
            "to numeric, and the target is the `Churn` flag."
        ),
        "ref_background": "Background",
        "ref_background_body": (
            "Inspired by [anesriad/Telco-Customer-Churn-ML]"
            "(https://github.com/anesriad/Telco-Customer-Churn-ML). "
            "Rebuilt from scratch, no code copied. That project ships FastAPI and MLflow; "
            "this one ships Streamlit."
        ),
        "ref_links": "Project links",
        "ref_links_body": (
            "- Repo: [rizuku-v2/telco-churn](https://github.com/rizuku-v2/telco-churn)\n"
            "- Live demo: [telco-churn-v2.streamlit.app](https://telco-churn-v2.streamlit.app/)\n"
            "- Author: [Rizki Fadhilah](https://github.com/rizuku-v2)"
        ),
        "ref_downloads": "Downloads",
        "ref_downloads_caption": "The dataset, the trained model, and every metrics table. No signup needed.",
        "ref_group_data": "Training data",
        "ref_group_model": "Model",
        "ref_group_metrics": "Metrics",
        "ref_missing": "{fname} (missing)",
    },
    "id": {
        # App shell
        "lang_label": "Bahasa",
        "nav_about": "Tentang",
        "nav_predict": "Prediksi",
        "nav_insights": "Wawasan",
        "nav_references": "Referensi",
        "sidebar_hint": "Model demo dari data 2020; sekadar petunjuk, bukan keputusan.",
        "sidebar_built_by": "Dibuat oleh [Rizki Fadhilah](https://github.com/rizuku-v2)",
        # About page
        "about_header": "Tentang proyek ini",
        "about_caption": "Siapa pembuatnya, apa fungsinya, dan seberapa akurat skornya.",
        "about_banner_missing": "Banner social-preview.png tidak ditemukan. Jalankan `python buat_social.py` dulu.",
        "about_author": "Penulis",
        "about_author_body": (
            "Dibuat oleh [Rizki Fadhilah](https://github.com/rizuku-v2). "
            "Kode ada di [rizuku-v2/telco-churn](https://github.com/rizuku-v2/telco-churn), "
            "demo live di [telco-churn-v2.streamlit.app](https://telco-churn-v2.streamlit.app/)."
        ),
        "about_project": "Proyek",
        "about_project_body": (
            "Klasifier churn pelanggan telekomunikasi yang memprediksi pelanggan mana "
            "yang kemungkinan berhenti, dari data kontrak, tagihan, dan pemakaian. "
            "Random Forest yang sudah dituning memberi skor pada tiap profil, "
            "dan aplikasi ini punya empat halaman: halaman arahan Tentang ini, formulir Prediksi "
            "dengan contoh profil, halaman Wawasan berisi metrik uji dan plot pelatihan, "
            "serta halaman Referensi berisi atribusi dan unduhan."
        ),
        "about_metrics_missing": "Berkas metrik tidak ditemukan. Jalankan `python train.py` dulu.",
        "about_metrics_unreadable": "Berkas metrik tidak bisa dibaca. Jalankan `python train.py` dulu.",
        "about_stack": "Teknologi",
        "about_stack_body": "Python, scikit-learn, Streamlit, pandas, matplotlib, joblib.",
        "about_enter": "Masuk ke aplikasi: Prediksi",
        # Predict page
        "predict_model_missing": "Berkas model tidak ditemukan. Jalankan `python train.py` dulu.",
        "predict_model_unreadable": "Berkas model tidak bisa dibaca atau rusak. Jalankan `python train.py` untuk melatih ulangnya.",
        "predict_title": "Prediksi churn",
        "predict_lede": "Isi profil pelanggan, lalu jalankan model.",
        "predict_sample_churn": "Contoh rawan churn",
        "predict_sample_loyal": "Contoh loyal",
        "predict_sample_median": "Contoh median",
        "predict_form_title": "Profil pelanggan",
        "predict_submit": "Prediksi",
        "predict_score_error": "Profil ini tidak bisa dinilai. Jalankan `python train.py` untuk melatih ulang model.",
        "predict_result": "Hasil",
        "predict_churn": "Churn: pelanggan ini kemungkinan akan berhenti ({model}).",
        "predict_stay": "Tidak churn: pelanggan ini kemungkinan bertahan ({model}).",
        "predict_high_recall": (
            "Terjaring pemindai recall-tinggi: layak dicek retensinya "
            "meski keputusan utama bilang bertahan."
        ),
        "predict_confidence": "Keyakinan",
        "predict_proba_text": "Probabilitas churn {proba}",
        "predict_threshold": "Ambang keputusan {threshold}, dituning untuk F1 maksimum pada prediksi out-of-fold CV.",
        "predict_calibrated": "Probabilitas terkalibrasi ({method}, cv={cv}); pemindai recall-tinggi di {screen}.",
        "predict_hint": "Model demo yang dilatih dari data IBM Telco 2020. Anggap skornya sebagai petunjuk, bukan fakta.",
        # Insights page
        "insights_title": "Wawasan",
        "insights_lede": "Nilai para model pada pelanggan yang tidak dipakai melatih.",
        "insights_metrics_missing": "Berkas metrik tidak ditemukan. Jalankan `python train.py` dulu.",
        "insights_metrics_unreadable": "Berkas metrik tidak bisa dibaca. Jalankan `python train.py` dulu.",
        "insights_table": "Metrik uji",
        "insights_note": (
            "Random Forest menang pada F1, metrik yang dioptimalkan saat tuning. "
            "Gradient Boosting sedikit lebih baik pada ROC-AUC tetapi recall churn-nya lebih rendah, "
            "sehingga lebih sedikit pelanggan yang akan berhenti yang tertangkap pada cutoff default."
        ),
        "insights_plot_eda": "Keseimbangan kelas dan churn per kontrak",
        "insights_plot_compare": "Perbandingan model pada data uji",
        "insights_plot_curves": "Kurva ROC dan precision-recall",
        "insights_plot_cm": "Confusion matrix pada ambang hasil tuning",
        "insights_plot_importance": "Fitur teratas berdasarkan permutation importance",
        "insights_plot_missing": "Plot {fname} tidak ditemukan. Jalankan `python train.py` dulu.",
        "insights_plot_unreadable": "Plot {fname} tidak bisa dibaca. Jalankan `python train.py` dulu.",
        # References page
        "ref_header": "Referensi",
        "ref_caption": "Sumber yang dipelajari aplikasi ini, yang menjalankannya, dan yang bisa dibawa pulang.",
        "ref_design": "Inspirasi desain",
        "ref_design_body": (
            "Tampilan aplikasi ini meminjam dari aplikasi Streamlit berikut, yang dipelajari sebagai referensi:\n\n"
            "- [Dasbor serah terima data science di SWAST]"
            "(https://data-science-at-swast-handover-poc-handover-yfa2kz.streamlit.app/): "
            "dasbor KPI lebar dengan kartu metrik dan kisi grafik. Tata letak halaman Wawasan berasal dari sini.\n"
            "- [Katalog tabel Snow](https://snow-table-catalog.streamlit.app/): "
            "penjelajahan lebar dengan tabel di depan. Menjadi acuan penyajian tabel metrik.\n"
            "- [Lembar contekan Streamlit](https://cheat-sheet.streamlit.app/) oleh daniellewisdl: "
            "pola widget. Tombol contoh dan formulir prediksi mengikuti contohnya.\n"
            "- [Galeri streamlit-extras](https://extras.streamlit.app/): "
            "ide gaya kartu metrik dan tata letak.\n"
            "- [prettymapp](https://prettymapp.streamlit.app/): "
            "gaya poster gelap. Gambar pratinjau sosial mengikuti semangat yang sama."
        ),
        "ref_datasets": "Dataset",
        "ref_datasets_body": (
            "- [Churn pelanggan IBM Telco di Kaggle]"
            "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn): "
            "7.043 baris dan 21 kolom. `customerID` dibuang, `TotalCharges` dipaksa "
            "menjadi numerik, dan targetnya adalah flag `Churn`."
        ),
        "ref_background": "Latar belakang",
        "ref_background_body": (
            "Terinspirasi oleh [anesriad/Telco-Customer-Churn-ML]"
            "(https://github.com/anesriad/Telco-Customer-Churn-ML). "
            "Dibangun ulang dari nol, tanpa menyalin kode. Proyek itu memakai FastAPI dan MLflow; "
            "yang ini memakai Streamlit."
        ),
        "ref_links": "Tautan proyek",
        "ref_links_body": (
            "- Repo: [rizuku-v2/telco-churn](https://github.com/rizuku-v2/telco-churn)\n"
            "- Demo live: [telco-churn-v2.streamlit.app](https://telco-churn-v2.streamlit.app/)\n"
            "- Penulis: [Rizki Fadhilah](https://github.com/rizuku-v2)"
        ),
        "ref_downloads": "Unduhan",
        "ref_downloads_caption": "Dataset, model terlatih, dan semua tabel metrik. Tanpa perlu daftar.",
        "ref_group_data": "Data latih",
        "ref_group_model": "Model",
        "ref_group_metrics": "Metrik",
        "ref_missing": "{fname} (hilang)",
    },
}


def get_lang() -> str:
    """Active language code, defaulting to Indonesian outside a session."""
    try:
        return st.session_state.get(LANG_KEY, "id")
    except Exception:
        return "id"


def t(key: str, **kwargs) -> str:
    """Translate *key* into the active language, formatting placeholders."""
    lang = get_lang()
    template = STRINGS.get(lang, STRINGS["id"]).get(key, STRINGS["id"].get(key, key))
    return template.format(**kwargs) if kwargs else template
