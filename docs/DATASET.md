# Dataset Telco Customer Churn — Kualitas Data & Rencana Pengembangan

Sumber: IBM Telco Customer Churn 2020 (rilis Kaggle/BlastChar).
Validator otomatis: `python scripts/audit_data.py` (saat ini: 11 PASS, 3 WARN, 0 FAIL).

## 1. Profil dataset

- **Ukuran:** 7043 baris data × 21 kolom (20 fitur + target `Churn`).
  "7044 baris" yang kadang disebut = 7043 baris + 1 baris header.
- **Target:** `Churn` = Yes 1869 (26,54%) / No 5174 (73,46%). Imbalanced ringan,
  tidak butuh SMOTE (lihat §6).
- **Koleksi:** satu snapshot statis, tanpa kolom waktu (tanggal join/tagihan).
  Artinya dependensi waktu antar-baris tidak bisa diuji, dan split temporal
  tidak dimungkinkan — lihat §4.

## 2. Tabel kualitas per kolom

| Kolom | Tipe (CSV) | Missing | Unik | Catatan terkonfirmasi |
|---|---|---|---|---|
| customerID | string | 0 | 7043 | Unik penuh; hanya identifier, sudah di-drop train.py |
| gender | string | 0 | 2 | Female 3488 / Male 3555; churn-rate selisih 0,8 pp → nyaris tanpa sinyal |
| SeniorCitizen | int | 0 | 2 (0/1) | 1142 senior (16,2%); churn 41,7% vs 23,6% → sinyal kuat |
| Partner | string | 0 | 2 | No 3641 (churn 33,0%) / Yes 3402 (19,7%) |
| Dependents | string | 0 | 2 | No 4933 (31,3%) / Yes 2110 (15,5%) |
| tenure | int | 0 | 73 (0–72) | Median 29, mean 32,37; 11 baris tenure=0 (lihat §3.1) |
| PhoneService | string | 0 | 2 | No 682 (25,0%) / Yes 6361 (26,7%) → sinyal lemah |
| MultipleLines | string | 0 | 3 | Konsisten 100% dgn PhoneService (No→"No phone service") |
| InternetService | string | 0 | 3 | DSL 2421 (19,0%) / Fiber optic 3096 (41,9%) / No 1526 (7,4%) → sinyal terkuat kedua |
| OnlineSecurity | string | 0 | 3 | "No internet service" sinkron 100% dgn InternetService=No |
| OnlineBackup | string | 0 | 3 | Idem; churn No 39,9% vs Yes 21,5% |
| DeviceProtection | string | 0 | 3 | Idem |
| TechSupport | string | 0 | 3 | Idem; churn No 41,6% vs Yes 15,2% |
| StreamingTV | string | 0 | 3 | Idem |
| StreamingMovies | string | 0 | 3 | Idem |
| Contract | string | 0 | 3 | Month-to-month 3875 (42,7%) / One year 1473 (11,3%) / Two year 1695 (2,8%) → prediktor terkuat |
| PaperlessBilling | string | 0 | 2 | Yes 4171 (33,6%) vs No 2872 (16,3%) |
| PaymentMethod | string | 0 | 4 | Electronic check 2365 (45,3%) vs otomatis ~16% → sinyal kuat |
| MonthlyCharges | float | 0 | 1585 | 18,25–118,75; median 70,35; **0 outlier IQR** |
| TotalCharges | **string** | **11 blank `' '`** | 6531 + blank | Blank = tepat 11 baris tenure=0; selebihnya numerik valid (lihat §3.1) |
| Churn | string | 0 | 2 | Yes/No bersih, tanpa varian kapital/whitespace |

## 3. Issue terkonfirmasi (angka terukur, bukan hipotesis)

Audit membedakan temuan vs hal yang *sudah diperiksa dan bersih*
(0 baris duplikat, 0 NaN eksplisit, 0 pelanggaran konsistensi
No-internet/No-phone, 0 kategori tak dikenal, 0 outlier MonthlyCharges).

### 3.1 TotalCharges blank ⇔ tenure = 0 (11 baris) — satu-satunya cacat data nyata
- Tepat 11 sel berisi satu spasi `' '`, dan tepat 11 baris `tenure == 0`;
  kedua himpunan identik (audit FAIL jika polanya berubah).
- Ke-11 baris: `Churn = No` semua; 10× `Two year` + 1× `One year` contract.
  Interpretasi: pelanggan baru yang belum punya tagihan kumulatif.
- Dampak ke pipeline: `train.py` mengoerce ke NaN lalu imputasi **median
  (~1397)** — pelanggan tenure 0 mendapat TotalCharges fiktif sekelas
  pelanggan 1,5 tahun. Ini train-serve skew kecil tapi nyata untuk form
  prediksi (kasus tenure=0 diisi median).
- Rekomendasi: imputasi 0 (atau `tenure × MonthlyCharges`), bukan median.
  Ditambah fitur `AvgCharges = TotalCharges / max(tenure, 1)` (§5) agar
  kasus tenure=0 tetap terdefinisi.
- ✅ **Implemented (train.py + feature_eng.py):** `FunctionTransformer`
  (`validate=False`, DataFrame in/out) sebagai langkah pertama pipeline
  mengisi TotalCharges blank/NaN menjadi 0 **hanya** pada baris tenure=0
  (train-serve konsisten, tanpa leakage); NaN lain tetap ke median-imputer.
  Median ~1397 untuk tenure=0 sudah tidak dipakai.

### 3.2 Multikolinearitas tenure–TotalCharges (corr 0,826)
- `corr(tenure, TotalCharges) = 0,826`; `corr(MonthlyCharges, TotalCharges) = 0,651`;
  `corr(tenure, MonthlyCharges) = 0,248`. Expected by design (tagihan kumulatif
  tumbuh dengan tenure), bukan bug. Aman untuk RandomForest/GB (pemilih fitur
  non-linier), berisiko untuk LogisticRegression tanpa regularisasi —
  pipeline sudah memakai `class_weight="balanced"` + tuning C, jadi tertangani.

### 3.3 `TotalCharges ≈ tenure × MonthlyCharges` TIDAK berlaku — dan itu wajar
- Median |TotalCharges − tenure×Monthly| = 29; mean 45,09; 873/7032 baris
  (12,4%) selisih > 100; maks 373,25. Sekitar 3204 baris TotalCharges di atas
  hasil kali, sisanya di bawah.
- Ini **bukan inkonsistensi**: TotalCharges adalah tagihan aktual kumulatif
  (diskon, prorata, perubahan paket di tengah jalan), bukan rumus.
  Jangan "memperbaiki" CSV agar memenuhi rumus — justru menghancurkan sinyal.

### 3.4 Ketidakseimbangan segmen ekstrem (peluang + risiko bias)
- tenure 0–6 bulan churn 52,9% vs 48–72 bulan 9,5%; Contract month-to-month
  42,7% vs two-year 2,8%; Fiber 41,9% vs No-internet 7,4%;
  Electronic check 45,3% vs kartu otomatis ~16%.
- Model mudah "malas": memprediksi lewat Contract/tenure saja. Threshold
  max-F1 dari kurva PR (sudah dipakai train.py) wajib dipertahankan, dan
  evaluasi per segmen (§5c/§6) perlu ditambahkan.

## 4. Leakage & validitas split

- **Tidak ada kebocoran target.** Pindai audit: tidak ada satu pun kolom
  kardinalitas rendah yang menebak Churn > 97% (akurasi satu-fitur terbaik
  ≈ Contract, jauh di bawah ambang). `customerID` unik per baris dan sudah
  di-drop dari fitur.
- **TotalCharges adalah fitur pasca-fakta yang sah dipakai**, dengan satu
  catatan: ia hanya terdefinisi untuk pelanggan berjalan. Untuk prospek baru
  (tenure=0) nilainya kosong — ditangani via imputasi 0 + `AvgCharges` (§5),
  bukan dengan membuang kolomnya (ia membawa sinyal riil).
- **Split acak stratified train.py VALID dan tidak perlu diganti.** Dataset
  tidak punya kolom timestamp/order, sehingga split temporal/grouped tidak
  dapat didefinisikan; tidak ada grup pelanggan berulang (customerID unik).
  Stratified 80/20 + StratifiedKFold-5 + `random_state=42` sudah benar untuk
  snapshot i.i.d. seperti ini. Yang perlu ditambah adalah *di atasnya*:
  kalibrasi probabilitas + monitoring drift (§6).

## 5. Rekomendasi pengembangan

### (a) Feature engineering baru yang aman (tanpa leakage; semua bisa dihitung dari form prediksi)

| Fitur | Definisi | Rasional |
|---|---|---|
| `tenure_bucket` | 0–6 / 7–12 / 13–24 / 25–48 / 49–72 | Menangkap non-linearitas churn (52,9% → 9,5%) yang skala linier lewatkan |
| `AvgCharges` | `TotalCharges / max(tenure, 1)` | Rata-rata tagihan/bulan; terdefinisi untuk tenure=0; memisahkan "mahal" dari "lama" |
| `n_addons` | hitung Yes di {OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies} (0–6) | Utilitas layanan; churn turun konsisten dengan tiap add-on |
| `no_internet` | `InternetService == "No"` | Menggantikan 6 kolom "No internet service" yang redundan |
| `fiber_mtm` | Fiber optic × month-to-month | Interaksi dua prediktor terkuat (segmen churn tertinggi) |
| `echeck_mtm` | Electronic check × month-to-month | Pola bayar manual + tanpa ikatan = risiko ganda |
| `senior_fiber` | SeniorCitizen × Fiber | Segmen 41,7% × 41,9% |
| `auto_pay` | PaymentMethod ∈ {Bank transfer, Credit card} | Lawan dari e-check; churn ~16% |
| `alone` | Partner=No × Dependents=No | Isolasi rumah tangga; masing-masing ~2× churn |

Semua memakai input yang tersedia saat prediksi → tidak ada leakage temporal.
✅ **Implemented, kecuali `no_internet`:** `AvgCharges`, `tenure_bucket`,
`n_addons`, `fiber_mtm`, `echeck_mtm`, `senior_fiber`, `auto_pay`, `alone`
dihitung di `feature_eng.impute_and_engineer` (satu langkah pipeline,
tanpa leakage). Definisi eksplisit: `auto_pay` = PaymentMethod ∈
{Bank transfer (automatic), Credit card (automatic)}; `alone` =
Partner=No & Dependents=No; biner/numerik → cabang numerik (scaling),
`tenure_bucket` (0-6/7-12/13-24/25-48/49+) → cabang kategorikal.
Kontrak artefak TIDAK berubah: `artifact['features']` tetap 19 kolom mentah
(form tidak berubah), `num_cols`/`cat_cols`/`num_ranges` tetap mentah —
turunan hanya hidup di dalam pipeline. `no_internet` sengaja tidak
ditambahkan (redundan dengan 6 kolom layanan yang sudah ada).

### (b) Kandidat dataset eksternal (nyata, publik)

> Kejujuran struktural dulu: `customerID` anonim tanpa kunci geografis/
> demografis, sehingga **row-level join pada data ini tidak mungkin**.
> Penggabungan realistis = (i) *schema-harmonized pooling* (tumpuk baris
> dengan skema diselaraskan) untuk pre-training/domain-adaptation, atau
> (ii) agregat per segmen. Dua kandidat di bawah memakai strategi (i).

**Kandidat 1 — Orange Telecom / BigML Telecom Churn (3333 baris, 21 variabel).**
Sumber: Kaggle `arashnic/telecom-churn-dataset` / `mnassrib/telecom-churn-datasets`
(cermin dataset klasik "Churn" BigML/Clementine: `state, account_length,
day_mins/eve_mins/night_mins/intl_mins, customer_service_calls, churn`).
Kolom join (harmonisasi, bukan key): target `churn` True/False→Yes/No;
`account_length`→`tenure`; paket/layanan→`Contract`/`InternetService`.
Risiko schema-mismatch: definisi tenure berbeda (lama akun vs bulan aktif);
fitur usage-menit tidak ada padanannya di IBM (harus di-drop atau diimputasi
model-based); beda pasar AS vs basis IBM → prior churn berbeda (14,5% vs
26,5%), wajib re-weight/re-calibrate, bukan gabung mentah.

**Kandidat 2 — Bank Customer Churn Modelling, `Churn_Modelling.csv` (10.000 baris).**
Sumber: Kaggle `shrutimechlearn/churn-modelling` (kompetisi churn-modelling;
kolom `CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts,
HasCrCard, IsActiveMember, EstimatedSalary, Exited`).
Kolom join (harmonisasi): `Exited`→`Churn`; `Tenure`→`tenure`;
`Gender`→`gender`; `Age≥60`→`SeniorCitizen`; `Geography`→ (kolom geo baru,
diisi "Unknown" untuk baris IBM).
Risiko schema-mismatch: **domain shift bank-vs-telco** (perilaku churn tabungan
≠ churn langganan); hanya ~4 kolom yang benar-benar sejajar; `Balance/Salary`
tanpa padanan. Hanya layak sebagai data auxiliary untuk pre-training
representasi + evaluasi generalisasi, dengan pelaporan metrik per-domain
terpisah. Jangan klaim "nambah 10k baris training" tanpa eksperimen ablasi.

**Opsi agregat (bersyarat, belum bisa sekarang):** data demografis wilayah
(BPS/FCC/Census) hanya bisa di-join jika form/aplikasi mulai mencatat atribut
wilayah atau segmen tarif — direkomendasikan sebagai kolom baru
(`region`, nullable) agar jalur ini terbuka, bukan sebagai join langsung hari ini.

### (c) Strategi validasi yang lebih kuat
1. **Kalibrasi probabilitas**: ✅ implemented — model terbaik (Random Forest)
   dibungkus `CalibratedClassifierCV(method="sigmoid", cv=5)`; `cv=5` int =
   StratifiedKFold tanpa shuffle (deterministik, tanpa randomness; sigmoid
   tidak memakai random_state; base estimator `random_state=42`). Artefak
   menyimpan kunci `calibration: {method: sigmoid, cv: 5}` dan pipeline
   yang tersimpan SUDAH terkalibrasi (yang dipakai halaman Predict).
   Threshold F1 terkalibrasi = 0.354 (sebelum kalibrasi+fitur baru: 0.491).
2. **Evaluasi per segmen**: ✅ implemented — `hasil_segmen.csv` (ditulis
   train.py): precision/recall/F1 + n + churn_rate per Contract ×
   tenure_bucket pada test set, memakai pipeline terkalibrasi pada threshold
   F1. Segmen terlemah: kontrak One year & Two year (F1 = 0,000 di semua
   bucket — model tidak pernah memprediksi churn di sana); di antara segmen
   yang diprediksi, Month-to-month 49+ terlemah (F1 0,471). Ditampilkan
   hanya sebagai CSV + dokumen — insights.py tidak diubah agar tidak merusak
   tes widget yang ada.
3. **Threshold sebagai kebijakan, bukan konstanta**: ✅ implemented —
   dua threshold tersimpan (`threshold` F1 = 0.354; `threshold_recall`
   = 0.209 untuk recall ≥ 0.85, F1 maks). Predict menampilkan probabilitas
   terkalibrasi + keputusan threshold F1 + penanda sekunder
   "Flagged by the high-recall screen" bila lolos threshold recall.
4. **Monitoring drift**: di `audit_data.py` sudah ada pindai churn-rate
   (batas 0,15–0,40); tambahkan PSI/KS bulanan untuk `MonthlyCharges`,
   `tenure`, dan proporsi Contract/Fiber di sisi serving vs training.

### (d) Apa yang TIDAK worth it — dan kenapa
- **Men-drop `TotalCharges`** ("itu proxy tenure"): salah — korelasinya dengan
  MonthlyCharges (0,65) membuktikan ia membawa variasi independen (diskon,
  riwayat paket). Drop = buang sinyal.
- **SMOTE/oversampling**: churn 26,5% + `class_weight="balanced"` + metrik F1/PR
  sudah cukup; sintetik pada data kategorikal dominan menambah noise,
  bukan informasi.
- **Deep learning / model besar**: 7043 baris tabuler → GBM/RF sudah di
  plafon bias-variance; kapasitas ekstra hanya menghafal noise.
- **Split temporal artifisial** (mis. potong by index/ID): ID anonim tanpa
  urutan waktu — potongan seperti itu *pura-pura* temporal dan memberi rasa
  aman palsu.
- **Join geografis sekarang**: tanpa kolom wilayah, agregat eksternal tidak
  punya kunci join — kumpulkan `region` dulu, baru bicarakan data BPS/FCC.
- **"Perbaiki" TotalCharges agar = tenure×Monthly**: menghancurkan sisa
  informasi tagihan aktual (diskon/prorata); selisihnya fitur, bukan bug.

## 6. Cara menjalankan ulang temuan ini

```bash
python scripts/audit_data.py   # exit 0 + ringkasan; exit 1 + ANOMALI bila menyimpang
```

Daftar cek: schema, row_count, duplicates, missing_values,
totalcharges_blank (fingerprint 11⇔tenure 0), tenure_range, monthly_range,
categories, seniorcitizen, service_consistency, target_leakage,
churn_rate, multicollinearity, charges_formula.

## 7. Data tambahan (Des 2026): kandidat, validasi, keputusan

Empat kandidat publik sejenis dinilai dengan validator ketat
`scripts/validasi_tambahan.py` (stdlib + pandas; skema 21-kolom identik,
domain ⊆ domain utama, dedup kunci non-ID + `customerID`, drift churn
≤ 15 pp, minimal 50 baris unik). Hasil: **0/4 lolos → tanpa
`data_tambahan.csv`; retrain data-utama-saja.**

| Kandidat | URL | Lisensi | Baris | sha256˘ | Keputusan |
|---|---|---|---:|---|---|
| IBM-official | `raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv` | Apache-2.0 | 7043 | `16320c9c…` | TOLAK: 7043/7043 duplikat-persis, 0 unik |
| MainakRepositor-Datasets | `raw.githubusercontent.com/MainakRepositor/Datasets/master/telco%20customer%20churn.csv` | Apache-2.0 (rehost) | 7043 | `88be4b93…` | TOLAK: 7043/7043 duplikat-persis, 0 unik |
| Gaurav34117-telco-customer-churn | `raw.githubusercontent.com/Gaurav34117/telco-customer-churn/main/data/raw/Telco-Customer-Churn.csv` | tak dinyatakan | 7043 | `88be4b93…` | TOLAK: identik dgn Mainak, 0 unik |
| KimathiNewton-Telco-Customer-Churn | `raw.githubusercontent.com/KimathiNewton/Telco-Customer-Churn/master/Datasets/telco_churn.csv` | tak dinyatakan | 5043 | `f4c2dc17…` | TOLAK skema: kolom asing `Unnamed: 0`; `SeniorCitizen`∈{True,False,0,1}, `Churn`∈{True,False,Yes,No,NaN} |

˘ 16 hex pertama sha256 bodi unduhan, dicetak validator tiap run.

Catatan penting: ketiga cermin 7043-baris tampak "baru 392 baris" bila
dedup hanya string-mentah (`84` vs `84.0` di `MonthlyCharges`), padahal
ke-392 `customerID`-nya sudah ada di data utama = pelanggan yang sama
dengan format float berbeda. Validator memakai kanonikalisasi numerik +
net kedua `customerID`, sehingga ketiganya 0 unik. Tanpa net kedua,
penggabungan akan menggandakan 392 pelanggan nyata (×3 cermin).

```bash
python scripts/validasi_tambahan.py          # exit 1: 0 lolos (laporan di atas)
python scripts/validasi_tambahan.py --strict # exit 1: drift<=10pp, minimal 200 unik
```

Retrain pasca-keputusan: `python train.py` 2×, hash `hasil_*.csv` +
`feature_importance.csv` identik antar-run (F1 RF 0.628, recall 0.781,
ROC-AUC 0.841 — sama dgn sebelum, sehingga README tak berubah).
Halaman Insights tak diubah: tetap akurat karena memetakan artefak yang
sama; tak ada seksi provenance karena tak ada data baru.
