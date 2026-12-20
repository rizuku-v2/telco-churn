"""Validator ketat kandidat data tambahan churn telco.

Memakai stdlib + pandas saja. Cara pakai dari project root::

    python scripts/validasi_tambahan.py [--strict]

Untuk tiap kandidat publik sejenis churn telco (direct-HTTP, tanpa login),
skrip mengunduh CSV, memvalidasi KETAT terhadap data utama
``Telco-Customer-Churn.csv``, membuang baris duplikat-persis, dan hanya
menggabung baris UNIK yang lolos ke ``data_tambahan.csv``.

Urutan cek per kandidat (gagal di satu cek = kandidat DITOLAK):
(a) skema: himpunan 21 kolom IBM sama persis (urutan tak penting;
    ``customerID`` boleh beda format, tapi tak boleh ada kolom asing);
(b) domain: tiap nilai kategori subset dari domain data utama, numerik
    dalam rentang utama, ``Churn`` hanya {Yes,No}, ``TotalCharges``
    koersibel numerik (blank untuk tenure=0 dimaklumi seperti data utama);
(c) overlap: baris duplikat-persis vs data utama (kunci: semua kolom
    non-ID, dinormalisasi string) DIBUANG; hanya baris unik dihitung;
(d) kewarasan distribusi: |churn-rate unik - churn-rate utama| <= 15 poin
    persen, kalau tidak = beda populasi, DITOLAK;
(e) minimal 50 baris unik lolos, kalau tidak DITOLAK.

Keputusan: gabung HANYA kandidat lolos (tulis ``data_tambahan.csv`` +
kolom ``sumber`` = URL). Bila nol kandidat lolos -> exit 1 + laporan
penolakan per kandidat (retrain tetap data-utama-saja).

``--strict`` mengetatkan ambang: drift <= 10 pp, minimal 200 baris unik.
Exit code: 0 bila >= 1 kandidat lolos (file ditulis), 1 bila tidak ada.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN_CSV = ROOT / "Telco-Customer-Churn.csv"
OUT_CSV = ROOT / "data_tambahan.csv"

EXPECTED_COLS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]
ID_COL = "customerID"
TARGET = "Churn"
NUM_COLS = ["tenure", "MonthlyCharges"]

MIN_UNIQUE_ROWS = 50
MAX_DRIFT = 0.15  # 15 poin persen
STRICT_MIN_UNIQUE_ROWS = 200
STRICT_MAX_DRIFT = 0.10
FETCH_TIMEOUT = 90

# Kandidat yang dinilai Des 2026 (direct-HTTP, tanpa kredensial).
# `baris` = jumlah baris data teramati saat penilaian (di luar header).
CANDIDATES = [
    {
        "nama": "IBM-official",
        "url": "https://raw.githubusercontent.com/IBM/"
               "telco-customer-churn-on-icp4d/master/data/"
               "Telco-Customer-Churn.csv",
        "lisensi": "Apache-2.0 (LICENSE di repo)",
        "baris": 7043,
    },
    {
        "nama": "MainakRepositor-Datasets",
        "url": "https://raw.githubusercontent.com/MainakRepositor/Datasets/"
               "master/telco%20customer%20churn.csv",
        "lisensi": "Apache-2.0 (LICENSE di repo; data rehost IBM)",
        "baris": 7043,
    },
    {
        "nama": "Gaurav34117-telco-customer-churn",
        "url": "https://raw.githubusercontent.com/Gaurav34117/"
               "telco-customer-churn/main/data/raw/Telco-Customer-Churn.csv",
        "lisensi": "tidak dinyatakan (tanpa file LICENSE)",
        "baris": 7043,
    },
    {
        "nama": "KimathiNewton-Telco-Customer-Churn",
        "url": "https://raw.githubusercontent.com/KimathiNewton/"
               "Telco-Customer-Churn/master/Datasets/telco_churn.csv",
        "lisensi": "tidak dinyatakan (tanpa file LICENSE)",
        "baris": 5043,
    },
]


@dataclass
class Hasil:
    """Hasil validasi satu kandidat."""

    nama: str
    url: str
    lolos: bool = False
    alasan: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    unik: pd.DataFrame | None = None


def norm(df: pd.DataFrame) -> pd.DataFrame:
    """Salinan string-normalisasi (strip; NaN -> '') untuk kunci dedup."""
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].astype(str).str.strip().replace({"nan": "", "NaN": ""})
    return out


def canon_num(s: pd.Series) -> pd.Series:
    """Kanonicalisasi serialisasi numerik ('84' vs '84.0' -> sama)."""
    v = pd.to_numeric(s.replace({"": None}), errors="coerce")

    def fmt(x) -> str:
        if pd.isna(x):
            return ""
        f = float(x)
        return str(int(f)) if f.is_integer() else str(f)

    return v.apply(fmt)


def canon(df: pd.DataFrame) -> pd.DataFrame:
    """Kunci dedup: string-normal + numerik-kanonik (anti beda format)."""
    out = norm(df)
    for c in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
        if c in out.columns:
            out[c] = canon_num(out[c])
    return out


def load_main(path: Path = MAIN_CSV) -> pd.DataFrame:
    """Muat data utama sebagai string (mentah, tanpa koersi)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def fetch(url: str, timeout: int = FETCH_TIMEOUT) -> tuple[bytes, pd.DataFrame]:
    """Unduh kandidat via HTTP langsung; kembalikan (bodi, frame)."""
    req = urllib.request.Request(url, headers={"User-Agent": "telco-churn-validator"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = resp.read()
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(body)
        tmp_path = tmp.name
    try:
        df = pd.read_csv(tmp_path, dtype=str, keep_default_na=False)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return body, df


def validate_frame(
    df: pd.DataFrame,
    main: pd.DataFrame,
    *,
    min_unique: int = MIN_UNIQUE_ROWS,
    max_drift: float = MAX_DRIFT,
) -> Hasil:
    """Validasi ketat satu frame kandidat terhadap data utama."""
    h = Hasil(nama="", url="")
    h.stats["baris"] = len(df)

    # --- (a) skema: himpunan kolom wajib identik ---
    got, want = set(df.columns), set(EXPECTED_COLS)
    if got != want:
        hilang = sorted(want - got)
        asing = sorted(got - want)
        h.alasan.append(f"skema: kolom hilang={hilang} kolom asing={asing}")
        return h

    # --- (b) domain nilai ---
    utama = norm(main)
    cand = norm(df)
    if sorted(cand[TARGET].unique().tolist()) == [] or set(
        cand[TARGET].unique()
    ) - {"Yes", "No"}:
        h.alasan.append(
            f"domain: Churn={sorted(cand[TARGET].unique().tolist())} "
            "di luar {Yes,No}"
        )
    for col in EXPECTED_COLS:
        if col in (ID_COL, TARGET, "TotalCharges", *NUM_COLS, "SeniorCitizen"):
            continue
        asing_vals = set(cand[col].unique()) - set(utama[col].unique())
        if asing_vals:
            h.alasan.append(
                f"domain: {col} memuat nilai asing={sorted(asing_vals)[:5]}"
            )
    senior = pd.to_numeric(cand["SeniorCitizen"], errors="coerce")
    if senior.isna().any() or set(senior.dropna().unique()) - {0, 1}:
        h.alasan.append(
            "domain: SeniorCitizen di luar {0,1} "
            f"(unik={sorted(cand['SeniorCitizen'].unique().tolist())[:6]})"
        )
    for col in NUM_COLS:
        v = pd.to_numeric(cand[col], errors="coerce")
        lo, hi = float(pd.to_numeric(utama[col], errors="coerce").min()), float(
            pd.to_numeric(utama[col], errors="coerce").max()
        )
        if v.isna().any():
            h.alasan.append(f"domain: {col} memuat {int(v.isna().sum())} non-numerik")
        elif float(v.min()) < lo or float(v.max()) > hi:
            h.alasan.append(
                f"domain: {col} [{v.min():.2f},{v.max():.2f}] di luar "
                f"rentang utama [{lo:.2f},{hi:.2f}]"
            )
    tc = pd.to_numeric(cand["TotalCharges"].replace({"": None}), errors="coerce")
    blank = cand["TotalCharges"] == ""
    nonblank_bad = tc.isna() & ~blank
    if nonblank_bad.any():
        h.alasan.append(
            f"domain: TotalCharges tak-koersibel {int(nonblank_bad.sum())} baris "
            f"(cth={cand.loc[nonblank_bad, 'TotalCharges'].iloc[0]!r})"
        )
    if h.alasan:
        return h

    # --- (c) overlap: buang duplikat-persis (kunci non-ID, kanonik) ---
    # Net ganda: (1) baris sama-persis setelah kanonikalisasi serialisasi
    # ('84' vs '84.0' tetap sama); (2) customerID yang sudah ada di data
    # utama = pelanggan yang sama -> duplikat walau serialisasinya beda.
    # Tanpa net kedua, cermin file yang sama (format float berbeda) akan
    # disangka "data baru" dan menggandakan pelanggan nyata.
    kunci = [c for c in EXPECTED_COLS if c != ID_COL]
    kanon_utama = canon(main)
    kanon_cand = canon(df)
    himpunan_utama = set(map(tuple, kanon_utama[kunci].values.tolist()))
    mask_baru = kanon_cand[kunci].apply(
        lambda r: tuple(r) not in himpunan_utama, axis=1
    )
    h.stats["duplikat_dibuang"] = int((~mask_baru).sum())
    sisa = df.loc[mask_baru].copy()
    id_utama = set(utama[ID_COL].tolist())
    mask_id_baru = ~norm(sisa)[ID_COL].isin(id_utama)
    h.stats["id_duplikat_dibuang"] = int((~mask_id_baru).sum())
    unik = sisa.loc[mask_id_baru].copy().reset_index(drop=True)
    h.stats["unik"] = int(len(unik))

    # --- (d) kewarasan distribusi pada baris unik ---
    if len(unik):
        rate_utama = float((utama[TARGET] == "Yes").mean())
        rate_unik = float((norm(unik)[TARGET] == "Yes").mean())
        h.stats["churn_utama"] = round(rate_utama, 4)
        h.stats["churn_unik"] = round(rate_unik, 4)
        h.stats["selisih_pp"] = round(abs(rate_unik - rate_utama) * 100, 2)
        if abs(rate_unik - rate_utama) > max_drift:
            h.alasan.append(
                f"drift: churn-rate unik {rate_unik:.1%} vs utama "
                f"{rate_utama:.1%} (selisih {h.stats['selisih_pp']} pp "
                f"> {max_drift * 100:.0f} pp) = beda populasi"
            )
            return h

    # --- (e) minimal baris unik ---
    if len(unik) < min_unique:
        h.alasan.append(
            f"volume: {len(unik)} baris unik < minimal {min_unique} "
            f"(duplikat-persis dibuang {h.stats['duplikat_dibuang']}, "
            f"ID-duplikat dibuang {h.stats['id_duplikat_dibuang']})"
        )
        return h

    h.lolos = True
    h.unik = unik
    return h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validasi ketat data tambahan churn.")
    ap.add_argument("--strict", action="store_true",
                    help="Ambang ketat: drift<=10pp, minimal 200 baris unik.")
    args = ap.parse_args(argv)
    min_unique = STRICT_MIN_UNIQUE_ROWS if args.strict else MIN_UNIQUE_ROWS
    max_drift = STRICT_MAX_DRIFT if args.strict else MAX_DRIFT

    if not MAIN_CSV.exists():
        print(f"GAGAL: data utama tidak ditemukan: {MAIN_CSV}")
        return 1
    main = load_main()
    rate = float((norm(main)[TARGET] == "Yes").mean())
    mode = "STRICT" if args.strict else "normal"
    print(f"data utama: {len(main)} baris, churn-rate {rate:.1%} (mode {mode})")

    hasil: list[Hasil] = []
    for c in CANDIDATES:
        h = Hasil(nama=c["nama"], url=c["url"])
        try:
            body, df = fetch(c["url"])
            h.stats["sha256"] = hashlib.sha256(body).hexdigest()[:16]
        except Exception as exc:  # noqa: BLE001 — alasan laporkan, bukan crash
            h.alasan.append(f"unduh: gagal mengambil URL ({exc})")
            hasil.append(h)
            continue
        r = validate_frame(df, main, min_unique=min_unique, max_drift=max_drift)
        r.nama, r.url = c["nama"], c["url"]
        r.stats.setdefault("sha256", h.stats.get("sha256", "-"))
        hasil.append(r)

    print("=" * 72)
    diterima: list[pd.DataFrame] = []
    for h in hasil:
        status = "LOLOS" if h.lolos else "TOLAK"
        print(f"[{status}] {h.nama}")
        print(f"  url: {h.url}")
        print(f"  lisensi: "
              f"{next(c['lisensi'] for c in CANDIDATES if c['nama'] == h.nama)}")
        print(f"  stats: {h.stats}")
        for a in h.alasan:
            print(f"  - {a}")
        if h.lolos and h.unik is not None:
            tmp = h.unik.copy()
            tmp["sumber"] = h.url
            diterima.append(tmp)

    if not diterima:
        print("=" * 72)
        print(f"KEPUTUSAN: 0/{len(hasil)} kandidat lolos -> "
              "TANPA data tambahan; retrain data-utama-saja.")
        print("data_tambahan.csv TIDAK ditulis.")
        return 1

    gab = pd.concat(diterima, ignore_index=True)
    gab.to_csv(OUT_CSV, index=False)
    print("=" * 72)
    print(f"KEPUTUSAN: {len(diterima)}/{len(hasil)} kandidat lolos, "
          f"{len(gab)} baris unik -> {OUT_CSV.name} ditulis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
