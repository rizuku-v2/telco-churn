# telco-churn

![telco-churn: telecom customer churn classifier + retention insights](social-preview.png)

[![ci](https://github.com/rizuku-v2/telco-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/rizuku-v2/telco-churn/actions/workflows/ci.yml) [![demo live](https://img.shields.io/badge/demo-live-brightgreen)](https://telco-churn-v2.streamlit.app/) [![python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org) [![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Also available in [Bahasa Indonesia](README.id.md).

Telecom customer churn classifier that predicts which customers are likely to leave, from contract, billing, and usage data. A tuned, sigmoid-calibrated Random Forest trained on 7,043 IBM Telco customers scores F1 0.628, recall 0.781, and ROC-AUC 0.841 on the held out test set. Try it live at https://telco-churn-v2.streamlit.app/

Built by [Rizki Fadhilah](https://github.com/rizuku-v2).

## What is inside

- About: author attribution and project identity, the landing page.
- Predict: fill in a customer profile and get a churn call with probability.
- Insights: test metrics and training plots for every model tried.
- References: design inspirations, dataset attribution, and direct downloads of the dataset, the model, and the metrics.

## Run locally

```bash
cd telco-churn
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Retrain the model

```bash
python train.py
```

This writes `model_churn.joblib`, the `hasil_*.csv` tables, and the plots in `gambar/`.

## Layout

- `app.py`, `app_pages/`: Streamlit app and its four pages
- `train.py`: CV baselines, tuning, threshold selection, plots
- `Telco-Customer-Churn.csv`: training data, committed in this repo
- `model_churn.joblib`: winning model (tuned Random Forest)
- `hasil_*.csv`, `gambar/`: metrics and plots
- `buat_social.py`, `social-preview.png`: social image generator and output
- `tests/`: tests run by CI

## Data

IBM Telco customer churn via Kaggle, 7,043 rows and 21 columns. `customerID` is dropped, `TotalCharges` is coerced to numeric, and the target is the `Churn` flag. Cite it via `CITATION.cff`.

## Attribution

- Dataset: [IBM Telco customer churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
- Inspiration: [anesriad/Telco-Customer-Churn-ML](https://github.com/anesriad/Telco-Customer-Churn-ML). Rebuilt from scratch, no code copied. That project ships FastAPI and MLflow; this one ships Streamlit.

## Design references

The look of this app borrows from these Streamlit apps, studied as references:

- [Data science at SWAST handover dashboard](https://data-science-at-swast-handover-poc-handover-yfa2kz.streamlit.app/): wide KPI dashboard with metric cards and a chart grid. This is where the Insights page layout comes from.
- [Snow table catalog](https://snow-table-catalog.streamlit.app/): immersive wide browsing with tables up front. Informed the metrics table presentation.
- [Streamlit cheat sheet](https://cheat-sheet.streamlit.app/) by daniellewisdl: widget patterns. The sample buttons and the prediction form follow its examples.
- [streamlit-extras gallery](https://extras.streamlit.app/): metric card and layout styling ideas.
- [prettymapp](https://prettymapp.streamlit.app/): dark poster style. The social preview image follows the same spirit.

## Credits

UI components: Streamlit. Model: scikit-learn Random Forest. Design: see references above. Data: see attribution above.

## Disclaimer

This is a demo model trained on 2020 data, not a retention plan. It learned churn patterns from one old IBM Telco snapshot, so it knows nothing about your current customers, your pricing, or your market. The score is a hint for exploration, not business advice. Test the model on your own data before you trust it with real decisions.

## License

MIT, see `LICENSE`.
