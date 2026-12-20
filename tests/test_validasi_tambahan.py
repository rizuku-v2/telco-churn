"""Unit tests for scripts/validasi_tambahan.py.

All fixtures are synthetic and tiny, built in tmp files/memory — these
tests NEVER download anything from the network.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "validasi_tambahan", ROOT / "scripts" / "validasi_tambahan.py"
)
vt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = vt
_spec.loader.exec_module(vt)

COLS = vt.EXPECTED_COLS


def base_row(**kw):
    row = {
        "customerID": "0000-AAAAA",
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": "10",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": "70.5",
        "TotalCharges": "700.5",
        "Churn": "No",
    }
    row.update(kw)
    return row


def make_main() -> pd.DataFrame:
    """8 baris: churn-rate 25%, mencakup domain yang dipakai fixture."""
    rows = [
        base_row(customerID=f"ID-{i:04d}", Churn="Yes" if i < 2 else "No",
                 Contract="Two year" if i % 3 == 0 else "Month-to-month",
                 InternetService="Fiber optic" if i % 2 else "DSL",
                 tenure=str(i * 9), MonthlyCharges="70.5",
                 TotalCharges=str(100.0 + i))
        for i in range(8)
    ]
    return pd.DataFrame(rows, columns=COLS)


@pytest.fixture
def main_df():
    return make_main()


def test_default_thresholds_match_contract():
    assert vt.MIN_UNIQUE_ROWS == 50
    assert vt.MAX_DRIFT == pytest.approx(0.15)
    assert vt.STRICT_MIN_UNIQUE_ROWS == 200
    assert vt.STRICT_MAX_DRIFT == pytest.approx(0.10)


def test_valid_new_rows_accepted(main_df):
    cand = pd.DataFrame(
        [
            base_row(customerID="NEW-0001", tenure="5", Churn="Yes",
                     TotalCharges="101.5"),
            base_row(customerID="NEW-0002", tenure="60", Churn="No",
                     Contract="Two year", InternetService="Fiber optic",
                     TotalCharges="102.5"),
            base_row(customerID="NEW-0003", tenure="30", Churn="No",
                     TotalCharges="103.5"),
        ],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, min_unique=3)
    assert h.lolos, h.alasan
    assert len(h.unik) == 3
    assert h.stats["duplikat_dibuang"] == 0


def test_exact_duplicates_dropped(main_df):
    dup = main_df.iloc[[0, 1]].copy()
    dup[vt.ID_COL] = ["NEW-0001", "NEW-0002"]  # ID beda, isi sama-persis
    new = pd.DataFrame(
        [base_row(customerID="NEW-0003", tenure="33", TotalCharges="104.5")],
        columns=COLS,
    )
    cand = pd.concat([dup, new], ignore_index=True)
    h = vt.validate_frame(cand, main_df, min_unique=1, max_drift=1.0)
    assert h.lolos, h.alasan
    assert h.stats["duplikat_dibuang"] == 2
    assert h.unik["customerID"].tolist() == ["NEW-0003"]


def test_same_customer_different_serialization_dropped(main_df):
    """'84' vs '84.0' = pelanggan sama, bukan data baru (kasus cermin IBM)."""
    row = dict(main_df.iloc[0].to_dict())
    assert row["MonthlyCharges"] == "70.5"  # fixture memakai desimal
    row["MonthlyCharges"] = "70.50"  # nilai sama, serialisasi beda
    row["TotalCharges"] = "100"  # main: '100.0', nilai sama
    cand = pd.DataFrame([row], columns=COLS)
    h = vt.validate_frame(cand, main_df, min_unique=1)
    assert not h.lolos
    assert h.stats["unik"] == 0
    assert h.stats["duplikat_dibuang"] == 1


def test_extra_column_rejected(main_df):
    cand = make_main().copy()
    cand["Unnamed: 0"] = range(len(cand))
    h = vt.validate_frame(cand, main_df)
    assert not h.lolos
    assert any("skema" in a for a in h.alasan)


def test_missing_column_rejected(main_df):
    cand = make_main().drop(columns=["Churn"])
    h = vt.validate_frame(cand, main_df)
    assert not h.lolos
    assert any("skema" in a for a in h.alasan)


def test_unknown_category_rejected(main_df):
    cand = pd.DataFrame(
        [base_row(customerID="NEW-0001", InternetService="Satellite")],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, min_unique=1)
    assert not h.lolos
    assert any("InternetService" in a for a in h.alasan)


def test_churn_domain_rejected(main_df):
    cand = pd.DataFrame(
        [base_row(customerID="NEW-0001", Churn="True")],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, min_unique=1)
    assert not h.lolos
    assert any("Churn" in a for a in h.alasan)


def test_totalcharges_garbage_rejected(main_df):
    cand = pd.DataFrame(
        [base_row(customerID="NEW-0001", TotalCharges="abc")],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, min_unique=1)
    assert not h.lolos
    assert any("TotalCharges" in a for a in h.alasan)


def test_drift_population_rejected(main_df):
    """Unik 100% churn vs utama 25% = beda populasi."""
    cand = pd.DataFrame(
        [base_row(customerID=f"NEW-{i:04d}", Churn="Yes",
                  tenure=str(3 + i), TotalCharges=str(100.5 + i))
         for i in range(4)],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, min_unique=3)
    assert not h.lolos
    assert any("drift" in a for a in h.alasan)


def test_min_unique_enforced(main_df):
    cand = pd.DataFrame(
        [base_row(customerID="NEW-0001", tenure="11", TotalCharges="105.5"),
         base_row(customerID="NEW-0002", tenure="22", TotalCharges="106.5")],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, max_drift=1.0)  # default minimal 50
    assert not h.lolos
    assert any("volume" in a for a in h.alasan)


def test_out_of_range_numeric_rejected(main_df):
    cand = pd.DataFrame(
        [base_row(customerID="NEW-0001", tenure="200")],
        columns=COLS,
    )
    h = vt.validate_frame(cand, main_df, min_unique=1)
    assert not h.lolos
    assert any("tenure" in a for a in h.alasan)
