# telco-churn

![telco-churn: klasifier churn pelanggan telekomunikasi + wawasan retensi](social-preview.png)

[![ci](https://github.com/rizuku-v2/telco-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/rizuku-v2/telco-churn/actions/workflows/ci.yml) [![demo live](https://img.shields.io/badge/demo-live-brightgreen)](https://telco-churn-v2.streamlit.app/) [![python](https://img.shields.io/badge/python-3.14-blue)](https://www.python.org) [![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Juga tersedia dalam [English](README.md).

Klasifier churn pelanggan telekomunikasi yang memprediksi pelanggan mana yang kemungkinan berhenti, dari data kontrak, tagihan, dan pemakaian. Random Forest yang sudah dituning dan dikalibrasi sigmoid, dilatih pada 7.043 pelanggan IBM Telco, mencetak F1 0.628, recall 0.781, dan ROC-AUC 0.841 pada data uji. Coba langsung di https://telco-churn-v2.streamlit.app/

Dibuat oleh [Rizki Fadhilah](https://github.com/rizuku-v2).

Aplikasi dwibahasa: ganti bahasa Inggris/Indonesia dari pemilih bahasa di sidebar.

## Isi aplikasi

- About (Tentang): atribusi penulis dan identitas proyek, halaman arahan.
- Predict (Prediksi): isi profil pelanggan dan dapatkan prediksi churn beserta probabilitasnya.
- Insights (Wawasan): metrik uji dan plot pelatihan untuk setiap model yang dicoba.
- References (Referensi): inspirasi desain, atribusi dataset, dan unduhan langsung dataset, model, serta metrik.

## Jalan lokal

```bash
cd telco-churn
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

## Latih ulang model

```bash
python train.py
```

Perintah ini menulis `model_churn.joblib`, tabel-tabel `hasil_*.csv`, dan plot-plot di `gambar/`.

## Tata letak

- `app.py`, `app_pages/`: aplikasi Streamlit dan keempat halamannya
- `i18n.py`: string Inggris/Indonesia dan helper `t()` untuk seluruh teks aplikasi
- `train.py`: baseline CV, tuning, pemilihan ambang, plot
- `Telco-Customer-Churn.csv`: data latih, ikut dikomit di repo ini
- `model_churn.joblib`: model pemenang (Random Forest hasil tuning)
- `hasil_*.csv`, `gambar/`: metrik dan plot
- `buat_social.py`, `social-preview.png`: generator gambar sosial dan hasilnya
- `tests/`: tes yang dijalankan CI

## Data

Churn pelanggan IBM Telco via Kaggle, 7.043 baris dan 21 kolom. `customerID` dibuang, `TotalCharges` dipaksa menjadi numerik, dan targetnya adalah flag `Churn`. Sitasi via `CITATION.cff`.

## Atribusi

- Dataset: [churn pelanggan IBM Telco di Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
- Inspirasi: [anesriad/Telco-Customer-Churn-ML](https://github.com/anesriad/Telco-Customer-Churn-ML). Dibangun ulang dari nol, tanpa menyalin kode. Proyek itu memakai FastAPI dan MLflow; yang ini memakai Streamlit.

## Referensi desain

Tampilan aplikasi ini meminjam dari aplikasi Streamlit berikut, yang dipelajari sebagai referensi:

- [Data science at SWAST handover dashboard](https://data-science-at-swast-handover-poc-handover-yfa2kz.streamlit.app/): dasbor KPI lebar dengan kartu metrik dan kisi grafik. Tata letak halaman Insights berasal dari sini.
- [Snow table catalog](https://snow-table-catalog.streamlit.app/): penjelajahan lebar dengan tabel di depan. Menjadi acuan penyajian tabel metrik.
- [Streamlit cheat sheet](https://cheat-sheet.streamlit.app/) oleh daniellewisdl: pola widget. Tombol contoh dan formulir prediksi mengikuti contohnya.
- [Galeri streamlit-extras](https://extras.streamlit.app/): ide gaya kartu metrik dan tata letak.
- [prettymapp](https://prettymapp.streamlit.app/): gaya poster gelap. Gambar pratinjau sosial mengikuti semangat yang sama.

## Kredit

Komponen UI: Streamlit. Model: Random Forest scikit-learn. Desain: lihat referensi di atas. Data: lihat atribusi di atas.

## Penafian

Ini adalah model demo yang dilatih dari data tahun 2020, bukan rencana retensi. Model ini mempelajari pola churn dari satu cuplikan IBM Telco yang lama, sehingga tidak tahu apa-apa tentang pelanggan, harga, maupun pasar Anda saat ini. Skornya adalah petunjuk untuk eksplorasi, bukan nasihat bisnis. Uji model pada data Anda sendiri sebelum memakainya untuk keputusan nyata.

## Lisensi

MIT, lihat `LICENSE`.
