"""Dataset, tipe variabel, preprocessing, dan jarak Gower (Bab 3 rancangan).

Alur utama:
    raw DataFrame  ->  infer_types()  ->  check_scenario()  ->  preprocess()  ->  PreparedData

PreparedData menyimpan matriks fitur hasil preprocessing (X), matriks jarak (D) bila
diperlukan keluarga K-Medoids, label referensi (y, hanya untuk evaluasi akhir), serta
catatan preprocessing untuk Experiment Log.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import config

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

TYPE_CHOICES = ("kontinu", "diskrit", "ordinal", "nominal")
ROLE_CHOICES = ("fitur", "label", "ID", "abaikan")


# =============================================================================
# Registri dataset demonstrasi (3.1, 3.6)
# =============================================================================
WHOLESALE_SPENDING = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
HEART_NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
HEART_ORDINAL = ["slope", "ca"]
HEART_NOMINAL = ["sex", "cp", "fbs", "restecg", "exang", "thal"]
SEEDS_COLS = ["area", "perimeter", "compactness", "length_kernel", "width_kernel",
              "asymmetry_coefficient", "length_kernel_groove"]

DATASETS = {
    "D1": dict(name="Breast Cancer Wisconsin Diagnostic", kind="numerik", file=None, uci_id=17),
    "D2": dict(name="Wholesale Customers (6 fitur pengeluaran)", kind="numerik",
               file="wholesale_customers.csv", uci_id=292),
    "D2b": dict(name="Wholesale Customers (pengeluaran + Channel + Region)", kind="campuran",
                file="wholesale_customers.csv", uci_id=292),
    "D3": dict(name="Heart Disease Cleveland", kind="campuran", file="heart_disease_cleveland.csv", uci_id=45),
    "D4": dict(name="Iris", kind="numerik", file=None, uci_id=53),
    "D5": dict(name="Seeds", kind="numerik", file="seeds.csv", uci_id=236),
}
MAIN_DATASETS = ("D1", "D2", "D3", "D4", "D5")


def dataset_available(code: str) -> bool:
    """True bila dataset dapat dimuat tanpa internet."""
    f = DATASETS[code]["file"]
    return f is None or os.path.exists(os.path.join(DATA_DIR, f))


def _download_uci(code: str) -> pd.DataFrame:
    """Unduh dari UCI lewat paket ucimlrepo, lalu simpan ke folder data/.

    Hanya dipanggil bila CSV belum ada. Memerlukan internet dan `pip install ucimlrepo`.
    """
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as e:  # pragma: no cover
        raise FileNotFoundError(
            f"File data/{DATASETS[code]['file']} belum ada. Jalankan `python scripts/download_data.py` "
            "(perlu internet dan paket ucimlrepo), atau salin CSV ke folder data/."
        ) from e
    meta = DATASETS[code]
    ds = fetch_ucirepo(id=meta["uci_id"])
    df = pd.concat([ds.data.features, ds.data.targets], axis=1) if ds.data.targets is not None else ds.data.features
    df.columns = [str(c) for c in df.columns]
    if code == "D5":   # seeds: target bernama 'class'
        rename = dict(zip(df.columns[:7], SEEDS_COLS))
        df = df.rename(columns=rename)
        if "class" not in df.columns:
            df = df.rename(columns={df.columns[-1]: "class"})
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(DATA_DIR, meta["file"]), index=False)
    return df


def _read_csv_or_download(code: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, DATASETS[code]["file"])
    if os.path.exists(path):
        return pd.read_csv(path)
    return _download_uci(code)


def load_dataset(code: str):
    """Muat dataset demonstrasi.

    Returns
    -------
    df : DataFrame mentah (fitur + label)
    types : dict kolom -> tipe variabel (3.4)
    roles : dict kolom -> peran (fitur/label/ID/abaikan)
    transforms : dict kolom -> 'log1p' bila ditransformasi (3.3 langkah 8)
    """
    if code == "D1":
        from sklearn.datasets import load_breast_cancer
        b = load_breast_cancer(as_frame=True)
        df = b.frame.rename(columns={"target": "diagnosis"})
        types = {c: "kontinu" for c in b.feature_names}
        roles = {c: "fitur" for c in b.feature_names}
        types["diagnosis"] = "nominal"; roles["diagnosis"] = "label"
        return df, types, roles, {}
    if code == "D4":
        from sklearn.datasets import load_iris
        b = load_iris(as_frame=True)
        df = b.frame.rename(columns={"target": "species"})
        types = {c: "kontinu" for c in b.feature_names}
        roles = {c: "fitur" for c in b.feature_names}
        types["species"] = "nominal"; roles["species"] = "label"
        return df, types, roles, {}
    if code in ("D2", "D2b"):
        df = _read_csv_or_download(code)
        types = {c: "kontinu" for c in WHOLESALE_SPENDING}
        roles = {c: "fitur" for c in WHOLESALE_SPENDING}
        for c in ("Channel", "Region"):
            if c in df.columns:
                types[c] = "nominal"
                roles[c] = "fitur" if code == "D2b" else "abaikan"
        transforms = {c: "log1p" for c in WHOLESALE_SPENDING}
        return df, types, roles, transforms
    if code == "D3":
        df = _read_csv_or_download(code)
        types, roles = {}, {}
        for c in HEART_NUMERIC:
            types[c], roles[c] = "kontinu", "fitur"
        for c in HEART_ORDINAL:
            types[c], roles[c] = "ordinal", "fitur"
        for c in HEART_NOMINAL:
            types[c], roles[c] = "nominal", "fitur"
        if "num" in df.columns:
            types["num"], roles["num"] = "nominal", "label"
        return df, types, roles, {}
    if code == "D5":
        df = _read_csv_or_download(code)
        lab = "class" if "class" in df.columns else df.columns[-1]
        types = {c: "kontinu" for c in df.columns if c != lab}
        roles = {c: "fitur" for c in df.columns if c != lab}
        types[lab], roles[lab] = "nominal", "label"
        return df, types, roles, {}
    raise KeyError(code)


def read_upload(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Baca file unggahan CSV/XLSX."""
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    raw = file_bytes.decode("utf-8", errors="replace")
    sep = ";" if raw.count(";") > raw.count(",") else ","
    return pd.read_csv(io.StringIO(raw), sep=sep)


# =============================================================================
# Tipe variabel dan skenario kesesuaian metode (3.3 langkah 7, Tabel 3.1)
# =============================================================================
def infer_types(df: pd.DataFrame) -> tuple[dict, dict]:
    """Tebakan awal tipe dan peran kolom; pengguna mengonfirmasi di Dataset Explorer."""
    types, roles = {}, {}
    n = len(df)
    for c in df.columns:
        s = df[c]
        lc = str(c).lower()
        if pd.api.types.is_numeric_dtype(s):
            u = s.nunique(dropna=True)
            is_int = np.allclose(s.dropna() % 1, 0) if u > 0 else True
            if u == n and is_int and ("id" in lc or lc.startswith("no")):
                types[c], roles[c] = "nominal", "ID"
            elif u <= 2:
                types[c], roles[c] = "nominal", "fitur"
            elif is_int:
                types[c], roles[c] = "diskrit", "fitur"
            else:
                types[c], roles[c] = "kontinu", "fitur"
        elif pd.api.types.is_datetime64_any_dtype(s):
            types[c], roles[c] = "nominal", "abaikan"
        else:
            u = s.nunique(dropna=True)
            if u == n or u > 0.5 * n:
                types[c], roles[c] = "nominal", "ID"   # teks bebas / ID
            else:
                types[c], roles[c] = "nominal", "fitur"
        if lc in ("label", "class", "target", "diagnosis", "species", "y"):
            roles[c] = "label"
    return types, roles


def effective_types(df: pd.DataFrame, types: dict, roles: dict, force_continuous: Optional[set] = None) -> dict:
    """Tipe efektif setelah aturan 3.4: diskrit u_v <= 7 -> ordinal, u_v > 7 -> kontinu."""
    force_continuous = force_continuous or set()
    out = {}
    for c, t in types.items():
        if roles.get(c) != "fitur":
            continue
        if t == "diskrit":
            u = df[c].nunique(dropna=True)
            if c in force_continuous or u > config.ORDINAL_UNIQUE_MAX:
                out[c] = "kontinu"
            else:
                out[c] = "ordinal"
        else:
            out[c] = t
    return out


@dataclass
class Scenario:
    code: str                 # S1..S5
    status: str               # NORMAL / WARNING / BLOCKED
    message: str
    methods: tuple            # metode yang diaktifkan
    distance: str             # 'euclidean' / 'gower' / '-'


def check_scenario(df: pd.DataFrame, types: dict, roles: dict, force_continuous: Optional[set] = None) -> Scenario:
    """Tetapkan skenario S1-S5 (Tabel 3.1)."""
    force_continuous = force_continuous or set()
    feats = [c for c, r in roles.items() if r == "fitur"]
    # S5: kolom tidak valid ikut terpilih (teks bebas / tanggal di-flag oleh pengguna sebagai ID/label)
    invalid = [c for c in feats if (not pd.api.types.is_numeric_dtype(df[c])) and types.get(c) in ("kontinu", "diskrit")]
    if invalid:
        return Scenario("S5", "BLOCKED",
                        f"Kolom {', '.join(map(str, invalid))} bukan numerik tetapi ditandai kontinu/diskrit. "
                        "Ubah tipenya atau keluarkan kolom ini untuk melanjutkan.", (), "-")
    if not feats:
        return Scenario("S5", "BLOCKED", "Belum ada kolom yang dipilih sebagai fitur.", (), "-")
    eff = effective_types(df, types, roles, force_continuous)
    num = [c for c, t in eff.items() if t == "kontinu"]
    kat = [c for c, t in eff.items() if t != "kontinu"]
    low_discrete = [c for c in feats if types.get(c) == "diskrit" and c not in force_continuous
                    and df[c].nunique(dropna=True) <= config.ORDINAL_UNIQUE_MAX]
    true_cat = [c for c in kat if c not in low_discrete]
    if not num:
        return Scenario("S4", "BLOCKED",
                        "Seluruh variabel kategorik. Versi ini memerlukan minimal satu variabel numerik. "
                        "Tambahkan variabel numerik atau gunakan metode khusus kategorik (misalnya K-Modes) di luar ClusterLab.",
                        (), "-")
    if not kat:
        forced = f" Variabel {', '.join(map(str, force_continuous))} dipaksa diperlakukan kontinu (dicatat di log)." if force_continuous else ""
        return Scenario("S1", "NORMAL",
                        "Seluruh variabel numerik. Keenam metode tersedia dan dibandingkan pada K yang sama." + forced,
                        config.ALL_METHODS, "euclidean")
    if not true_cat:
        msg = "; ".join(f"{c} hanya memiliki {df[c].nunique()} nilai unik" for c in low_discrete)
        return Scenario("S2", "WARNING",
                        f"Variabel diskrit bernilai sedikit diperlakukan sebagai ordinal ({msg}). Keluarga K-Means "
                        "dinonaktifkan. Centang 'perlakukan sebagai kontinu' untuk mengaktifkannya; pilihan ini dicatat di log.",
                        config.KMEDOIDS_FAMILY, "gower")
    return Scenario("S3", "WARNING",
                    f"Data campuran terdeteksi (ordinal/nominal: {', '.join(map(str, kat))}). Rata-rata tidak bermakna untuk "
                    "variabel kategorik sehingga hanya keluarga K-Medoids dengan jarak Gower yang dijalankan.",
                    config.KMEDOIDS_FAMILY, "gower")


def limit_status(name: str, value: float) -> str:
    """Status NORMAL/WARNING/BLOCKED untuk batas 3.7."""
    lo, hi = config.LIMITS[name]
    if name == "p" and value < 2:
        return "BLOCKED"
    if value <= lo:
        return "NORMAL"
    if value <= hi:
        return "WARNING"
    return "BLOCKED"


def skew_suggestions(df: pd.DataFrame, cols) -> list:
    """Variabel kontinu yang disarankan log1p: min >= 0 dan skewness > 2 (3.3 langkah 8)."""
    out = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) > 2 and s.min() >= 0 and s.skew() > config.SKEW_SUGGEST_LOG1P:
            out.append((c, float(s.skew())))
    return out


# =============================================================================
# Jarak Gower (3.4, persamaan 3.1-3.2)
# =============================================================================
def gower_distance(F: pd.DataFrame, types: dict, dtype=np.float32) -> np.ndarray:
    """Matriks jarak Gower n x n.

    d_ij = sum_v delta_ijv d_ijv / sum_v delta_ijv            (3.1)
    d_ijv = |x_iv - x_jv| / R_v           (kontinu)          (3.2)
          = |z_iv - z_jv|, z=(r-1)/(M-1)  (ordinal)
          = I(x_iv != x_jv)               (nominal/biner)
    delta_ijv = 0 bila salah satu nilai hilang.
    """
    n = len(F)
    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    for c in F.columns:
        t = types[c]
        col = F[c]
        miss = col.isna().to_numpy()
        valid = (~miss)[:, None] & (~miss)[None, :]
        if t == "kontinu":
            x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            R = np.nanmax(x) - np.nanmin(x)
            if not np.isfinite(R) or R == 0:
                continue
            xv = np.where(miss, 0.0, x)
            d = np.abs(xv[:, None] - xv[None, :]) / R
        elif t == "ordinal":
            cats = sorted(col.dropna().unique())
            M = len(cats)
            if M <= 1:
                continue
            rank = col.map({v: i + 1 for i, v in enumerate(cats)}).to_numpy(dtype=float)
            z = np.where(miss, 0.0, (rank - 1) / (M - 1))
            d = np.abs(z[:, None] - z[None, :])
        else:  # nominal / biner
            codes = pd.Categorical(col).codes.astype(np.int64)
            d = (codes[:, None] != codes[None, :]).astype(float)
        num += np.where(valid, d, 0.0)
        den += valid
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(den > 0, num / den, 0.0)
    np.fill_diagonal(D, 0.0)
    return D.astype(dtype)


def euclidean_distance(X: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Matriks jarak Euclidean n x n (untuk keluarga K-Medoids pada data numerik)."""
    sq = (X ** 2).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.maximum(D2, 0, out=D2)
    D = np.sqrt(D2)
    np.fill_diagonal(D, 0.0)
    return D.astype(dtype)


# =============================================================================
# Preprocessing (3.3)
# =============================================================================
@dataclass
class PreparedData:
    name: str
    X: Optional[np.ndarray]          # matriks numerik terstandardisasi (None untuk jalur Gower)
    D: Optional[np.ndarray]          # matriks jarak n x n (keluarga K-Medoids)
    y: Optional[np.ndarray]          # label referensi; hanya untuk ARI/NMI di akhir
    features: list
    eff_types: dict
    scenario: Scenario
    distance: str                    # 'euclidean' / 'gower'
    frame: pd.DataFrame              # fitur setelah pembersihan (sebelum Z-score), untuk visualisasi/profil
    notes: list = field(default_factory=list)
    code: str = ""

    @property
    def n(self) -> int:
        return len(self.frame)

    @property
    def p(self) -> int:
        return len(self.features)

    def distance_matrix(self) -> np.ndarray:
        """Matriks jarak (dibuat sekali, lalu disimpan)."""
        if self.D is None:
            self.D = euclidean_distance(self.X)
        return self.D


def preprocess(df: pd.DataFrame, types: dict, roles: dict, transforms: Optional[dict] = None,
               missing: str = "drop", force_continuous: Optional[set] = None, name: str = "data",
               code: str = "") -> PreparedData:
    """Preprocessing sesuai 3.3.

    1. pisahkan kolom label/ID dari fitur; 2. tangani missing; 3. hapus duplikat (dicatat);
    4. hapus variabel konstan; 5. tetapkan skenario (Tabel 3.1); 6. log1p (langkah 8);
    7. Z-score untuk jalur numerik, Gower untuk jalur campuran.
    """
    transforms = transforms or {}
    force_continuous = force_continuous or set()
    notes = []
    feats = [c for c, r in roles.items() if r == "fitur" and c in df.columns]
    labels = [c for c, r in roles.items() if r == "label" and c in df.columns]
    work = df[feats + labels].copy()
    n0 = len(work)

    # (2) missing value pada fitur
    n_miss = int(work[feats].isna().any(axis=1).sum())
    if n_miss:
        if missing == "drop":
            work = work.dropna(subset=feats)
            notes.append(f"{n_miss} baris dengan missing value dihapus ({n0} -> {len(work)}).")
        else:
            for c in feats:
                if work[c].isna().any():
                    if types.get(c) in ("kontinu", "diskrit"):
                        work[c] = work[c].fillna(work[c].median())
                    else:
                        work[c] = work[c].fillna(work[c].mode().iloc[0])
            notes.append(f"{n_miss} baris dengan missing value diimputasi (median/modus).")
    # (3) duplikat: dicatat, tidak dihapus otomatis
    n_dup = int(work[feats].duplicated().sum())
    if n_dup:
        notes.append(f"{n_dup} baris duplikat terdeteksi (tidak dihapus).")
    # (4) variabel konstan
    const = [c for c in feats if work[c].nunique(dropna=True) <= 1]
    if const:
        feats = [c for c in feats if c not in const]
        notes.append(f"Variabel konstan dikeluarkan: {', '.join(map(str, const))}.")
    work = work.reset_index(drop=True)

    roles2 = {c: ("fitur" if c in feats else roles[c]) for c in roles if c in df.columns}
    for c in const:
        roles2[c] = "abaikan"
    scen = check_scenario(work, types, roles2, force_continuous)
    eff = effective_types(work, types, roles2, force_continuous)

    F = work[feats].copy()
    # (6) log1p (3.3 langkah 8)
    logged = [c for c in feats if transforms.get(c) == "log1p" and eff.get(c) == "kontinu"]
    for c in logged:
        F[c] = np.log1p(pd.to_numeric(F[c]).clip(lower=0))
    if logged:
        notes.append(f"Transformasi log1p: {', '.join(map(str, logged))}.")

    y = None
    if labels:
        y = pd.Categorical(work[labels[0]]).codes.astype(int)
        if code == "D3":   # num 0 = tidak ada, 1-4 = ada penyakit (3.6)
            y = (work[labels[0]].to_numpy() > 0).astype(int)

    X, D = None, None
    if scen.distance == "euclidean":
        A = F.to_numpy(dtype=float)
        mu, sd = A.mean(0), A.std(0, ddof=0)
        sd[sd == 0] = 1.0
        X = (A - mu) / sd
        notes.append("Standardisasi Z-score pada seluruh fitur.")
    elif scen.distance == "gower":
        D = gower_distance(F, eff)
        notes.append("Jarak Gower dihitung (tanpa Z-score terpisah).")
    return PreparedData(name=name, X=X, D=D, y=y, features=feats, eff_types=eff, scenario=scen,
                        distance=scen.distance, frame=work[feats].copy(), notes=notes, code=code)


def prepare_dataset(code: str) -> PreparedData:
    """Muat + preprocess dataset demonstrasi dengan konfigurasi rancangan."""
    df, types, roles, transforms = load_dataset(code)
    return preprocess(df, types, roles, transforms, missing="drop", name=DATASETS[code]["name"], code=code)
