[![Demo](https://img.shields.io/badge/demo-TODO_update_streamlit_url-blue)](https://share.streamlit.io/)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

# Telco churn classifier

Predicts which telecom customers are likely to leave, from contract, billing, and usage data. A tuned Random Forest scores each profile in a small Streamlit app with a dark financial theme.

## Features

- One click prediction with churn probability and confidence
- Three sample profiles (churn-prone, loyal, median) for quick tries
- Insights page with test metrics and training plots
- Reproducible training script with CV baselines, tuning, and threshold selection

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain

```bash
python train.py
```

This rebuilds `model_churn.joblib`, the `hasil_*.csv` tables, and the plots in `gambar/`.

## Layout

- `app.py` - navigation and sidebar
- `app_pages/predict.py` - prediction form
- `app_pages/insights.py` - metrics and plots
- `train.py` - training script
- `tests/test_app.py` - AppTest suite

## Data

IBM Telco customer churn via Kaggle, 7043 rows and 21 columns. `customerID` is dropped, `TotalCharges` is coerced to numeric, and the target is the `Churn` flag.

## Attribution

Inspired by [anesriad/Telco-Customer-Churn-ML](https://github.com/anesriad/Telco-Customer-Churn-ML). Rebuilt from scratch, no code copied. That project ships FastAPI and MLflow; this one ships Streamlit.

## License

MIT, see [LICENSE](LICENSE).
