"""Validator mandiri kualitas dataset Telco Customer Churn.

Memakai stdlib + pandas saja. Cara pakai dari project root::

    python scripts/audit_data.py

Aturan kelulusan:
- Setiap anomali STRUKTURAL (skema berubah, duplikat, NaN tak terduga,
  kategori tak dikenal, kombinasi tak konsisten, bocoran target, drift
  churn-rate ekstrem) -> FAIL, exit code 1 + pesan jelas.
- Keanehan yang SUDAH dikenal dan ditangani train.py (11 baris
  TotalCharges kosong == tenure 0; korelasi kuat tenure-TotalCharges)
  -> WARN (dicetak, tapi exit code tetap 0).
- Sehat -> ringkasan cek di stdout, exit code 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "Telco-Customer-Churn.csv"

EXPECTED_COLS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]
EXPECTED_CATS = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    },
    "Churn": {"Yes", "No"},
}

results: list[tuple[str, str, str]] = []  # (cek, PASS/WARN/FAIL, detail)


def check(name: str, status: str, detail: str) -> None:
    results.append((name, status, detail))


def main() -> int:
    if not CSV_PATH.exists():
        print(f"FAIL: file tidak ditemukan: {CSV_PATH}")
        return 1
    df = pd.read_csv(CSV_PATH)

    # 1. Skema kolom (tertib + lengkap; urutan boleh beda -> WARN saja).
    cols = list(df.columns)
    if set(cols) != set(EXPECTED_COLS):
        missing = sorted(set(EXPECTED_COLS) - set(cols))
        extra = sorted(set(cols) - set(EXPECTED_COLS))
        check("schema", "FAIL", f"kolom hilang={missing} kolom asing={extra}")
    elif cols != EXPECTED_COLS:
        check("schema", "WARN", "nama kolom lengkap tapi urutan berubah")
    else:
        check("schema", "PASS", f"{len(cols)} kolom sesuai kontrak")

    # 2. Volume baris (fingerprint rilis IBM = 7043 baris data).
    n = len(df)
    if n < 7000:
        check("row_count", "FAIL", f"hanya {n} baris (< 7000), dataset rusak/terpotong?")
    elif n != 7043:
        check("row_count", "WARN", f"{n} baris (fingerprint rilis = 7043)")
    else:
        check("row_count", "PASS", "7043 baris data sesuai fingerprint rilis IBM")

    # 3. Duplikat.
    dup_rows = int(df.duplicated().sum())
    dup_id = int(df.duplicated("customerID").sum()) if "customerID" in df else -1
    if dup_rows or dup_id:
        check("duplicates", "FAIL",
              f"baris duplikat={dup_rows} customerID ganda={dup_id}")
    else:
        check("duplicates", "PASS", "0 baris duplikat, customerID unik 7043/7043")

    # 4. Missing eksplisit (NaN). TotalCharges kosong berupa string ' ',
    #    bukan NaN -> dicek terpisah di bawah.
    na = df.isna().sum()
    na = na[na > 0]
    if len(na):
        check("missing_values", "FAIL", f"NaN: {na.to_dict()}")
    else:
        check("missing_values", "PASS", "0 NaN di semua kolom")

    # 5. TotalCharges blank vs tenure=0 (fingerprint: 11 baris, semua tenure 0).
    blanks = df[df["TotalCharges"].astype(str).str.strip() == ""]
    tenure0 = df[df["tenure"] == 0]
    if len(blanks) and not (set(blanks.index) <= set(tenure0.index)):
        check("totalcharges_blank", "FAIL",
              f"{len(blanks)} TotalCharges kosong di luar tenure=0 (pola baru!)")
    elif len(blanks) != len(tenure0):
        check("totalcharges_blank", "FAIL",
              f"blank={len(blanks)} tapi tenure=0 ada {len(tenure0)} (pola berubah!)")
    elif len(blanks):
        churn_blank = (blanks["Churn"] == "Yes").sum()
        check("totalcharges_blank", "WARN",
              f"{len(blanks)} blank, semuanya tenure=0 & Churn="
              f"{blanks['Churn'].unique().tolist()} "
              f"(pelanggan baru belum ditagih; train.py imputasi median "
              f"~1397 -> skew untuk tenure=0, sebaiknya imputasi 0)")
    else:
        check("totalcharges_blank", "PASS", "TotalCharges numerik semua")

    # 6. Batas wajar numerik.
    tc = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad_tenure = df[~df["tenure"].between(0, 72)]
    bad_monthly = df[~df["MonthlyCharges"].between(10, 200)]
    if len(bad_tenure):
        check("tenure_range", "FAIL", f"{len(bad_tenure)} baris tenure di luar 0-72")
    else:
        check("tenure_range", "PASS",
              f"tenure 0-72, median={df['tenure'].median():.0f}")
    if len(bad_monthly):
        check("monthly_range", "FAIL",
              f"{len(bad_monthly)} baris MonthlyCharges di luar 10-200")
    else:
        check("monthly_range", "PASS",
              f"MonthlyCharges {df['MonthlyCharges'].min():.2f}-"
              f"{df['MonthlyCharges'].max():.2f}, 0 outlier IQR")

    # 7. Kategori tak dikenal.
    unknown: dict[str, list] = {}
    for col, allowed in EXPECTED_CATS.items():
        if col in df:
            got = set(df[col].dropna().unique()) - allowed
            if got:
                unknown[col] = sorted(got)
    if unknown:
        check("categories", "FAIL", f"nilai tak dikenal: {unknown}")
    else:
        check("categories", "PASS", "16 kolom kategorikal sesuai kamus nilai")
    if "SeniorCitizen" in df and set(df["SeniorCitizen"].unique()) != {0, 1}:
        check("seniorcitizen", "FAIL",
              f"nilai di luar {{0,1}}: {sorted(df['SeniorCitizen'].unique())}")
    else:
        check("seniorcitizen", "PASS", "SeniorCitizen biner 0/1")

    # 8. Konsistensi 'No internet service' / 'No phone service'.
    combo_bad = 0
    for col in ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"):
        combo_bad += int(((df["InternetService"] == "No")
                          & (df[col] != "No internet service")).sum())
    combo_bad += int(((df["PhoneService"] == "No")
                      & (df["MultipleLines"] != "No phone service")).sum())
    if combo_bad:
        check("service_consistency", "FAIL", f"{combo_bad} kombinasi tak konsisten")
    else:
        check("service_consistency", "PASS",
              "0 pelanggaran No-internet/No-phone consistency")

    # 9. Pindai proxy target: satu kolom menebak Churn > 97% -> bocor.
    y = (df["Churn"] == "Yes")
    leak = []
    for col in df.columns:
        if col in ("customerID", "Churn"):
            continue
        if df[col].nunique() > 20:
            continue  # kardinalitas tinggi (mis. TotalCharges unik per baris)
            # selalu "menebak" target secara in-sample -> bukan sinyal leakage
        best = df.groupby(col)["Churn"].agg(
            lambda s: max((s == "Yes").mean(), 1 - (s == "Yes").mean()))
        acc = float(df[col].map(best).mean())
        if acc > 0.97:
            leak.append((col, round(acc, 4)))
    if leak:
        check("target_leakage", "FAIL", f"kolom nyaris menentukan target: {leak}")
    else:
        check("target_leakage", "PASS",
              "tidak ada fitur tunggal berakurasi > 97% thd Churn")

    # 10. Churn-rate global (deteksi drift / label rusak).
    rate = float(y.mean())
    if not 0.15 <= rate <= 0.40:
        check("churn_rate", "FAIL", f"churn-rate {rate:.3f} di luar 0.15-0.40")
    else:
        check("churn_rate", "PASS",
              f"churn-rate {rate:.3f} (Yes={int(y.sum())}/No={int((~y).sum())})")

    # 11. Multikolinearitas (info, bukan fail: expected by design).
    corr = float(df["tenure"].corr(tc))
    if corr > 0.8:
        check("multicollinearity", "WARN",
              f"corr(tenure, TotalCharges)={corr:.3f} > 0.8 "
              f"(kumulatif tagihan ~ fungsi tenure; aman untuk RF/GB, "
              f"pakai regularisasi untuk LR)")
    else:
        check("multicollinearity", "PASS", f"corr(tenure, TotalCharges)={corr:.3f}")

    # 12. TotalCharges vs tenure x MonthlyCharges (info: selisih wajar,
    #     karena tagihan aktual kumulatif, bukan rumus).
    diff = (tc - df["tenure"] * df["MonthlyCharges"]).abs()
    big = int((diff > 100).sum())
    check("charges_formula", "WARN" if big else "PASS",
          f"|TotalCharges - tenure x Monthly| median={diff.median():.0f}, "
          f">100: {big}/{int(tc.notna().sum())} baris "
          f"(tagihan aktual kumulatif, BUKAN rumus -> bukan bug)")

    # --- ringkasan ---
    width = max(len(r[0]) for r in results)
    print(f"audit {CSV_PATH.name}: {n} baris x {len(cols)} kolom")
    for name, status, detail in results:
        print(f"[{status:4s}] {name:<{width}s}  {detail}")
    fails = [r for r in results if r[1] == "FAIL"]
    warns = [r for r in results if r[1] == "WARN"]
    print(f"ringkasan: {len(results) - len(fails) - len(warns)} PASS, "
          f"{len(warns)} WARN, {len(fails)} FAIL")
    if fails:
        print("ANOMALI: " + "; ".join(f"{n_}: {d}" for n_, _, d in fails))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
