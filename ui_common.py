"""Modul UI bersama ClusterLab: design system, kerangka halaman, state sesi, grafik, dan tabel.

Tujuan: satu tempat untuk semua elemen tampilan agar 11 halaman konsisten (Brief v3, Bagian 4-5),
tanpa mengubah logika analisis di paket `clusterlab/`.

Bagian rancangan yang diwujudkan:
    Brief v3 Bagian 4 (design system), 5 (application shell), 7 (aturan integritas ilmiah);
    Rancangan Revisi 5 Bagian 12.3 (Experiment Log) dan 12.5 (konteks eksekusi).

Isi file:
    BAGIAN 1  Konstanta design system (warna antarmuka, warna metode, warna cluster, format angka)
    BAGIAN 2  Registri halaman (dipakai st.navigation dan tautan antarhalaman)
    BAGIAN 3  State sesi
    BAGIAN 4  CSS tambahan dan kerangka halaman (header, konteks, badge, empty state)
    BAGIAN 5  Data dan hasil (dataset demo, hasil offline, pencatatan run)
    BAGIAN 6  Tabel berformat
    BAGIAN 7  Grafik (template Plotly, konvergensi, boxplot, proyeksi 2D)

State sesi yang dibaca/ditulis (kunci lama dipertahankan):
    prep, K, k_table, k_cons, run_config, log, curves, labels, solutions, last_batch, sens_session,
    serta kunci UI baru: failed_runs, lab_status, viz_run, demo_autorun.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from clusterlab import config, data, experiment

# =============================================================================
# BAGIAN 1 — Konstanta design system
# Semua warna dan format didefinisikan sekali di sini dan dipakai ulang di setiap halaman.
# =============================================================================

# Warna antarmuka (Brief v3, Bagian 4.1).
NAVY = "#142D4E"         # sidebar, judul, teks utama
BLUE = "#2864A5"         # tombol utama, tautan, status aktif, informasi
BG = "#F3F6FA"           # latar area konten
SURFACE = "#FFFFFF"      # kartu, wadah grafik, tabel
TEXT_2 = "#64748B"       # teks sekunder (>= 14 px)
TEXT_SMALL = "#526079"   # teks kecil (< 14 px), kontras memenuhi WCAG AA di atas BG
BORDER = "#E2E8F0"       # garis tepi kartu dan pemisah tabel
SUCCESS = "#2F855A"      # NORMAL, run selesai
WARNING = "#B7791F"      # WARNING
ERROR = "#C53030"        # BLOCKED, run gagal

# Pasangan (latar tipis, teks) untuk badge status.
_BADGE = {
    "NORMAL": ("#E6F4EC", SUCCESS), "WARNING": ("#FBF1DF", WARNING), "BLOCKED": ("#FBE7E7", ERROR),
    "Ready": ("#EEF2F7", TEXT_SMALL), "Running": ("#E5EEF8", BLUE),
    "Completed": ("#E6F4EC", SUCCESS), "Failed": ("#FBE7E7", ERROR),
    "info": ("#E5EEF8", BLUE),
}

# Warna metode, dipakai di semua grafik perbandingan (Brief v3, Bagian 4.2):
# baseline = slate, GA = biru, SA = amber; keluarga K-Means lebih terang, K-Medoids lebih gelap.
PALETTE = {
    "K-Means": "#94A3B8", "GA-K-Means": "#2864A5", "SA-K-Means": "#D69E2E",
    "PAM": "#475569", "GA-K-Medoids": "#142D4E", "SA-K-Medoids": "#975A16",
}
METHOD_ORDER = list(config.KMEANS_FAMILY) + list(config.KMEDOIDS_FAMILY)

# Nama tampilan panjang; di legenda/tabel ringkas cukup nama pendek (Brief v3, Bagian 0).
METHOD_LONG = {m: m for m in METHOD_ORDER}
METHOD_LONG["PAM"] = "PAM (K-Medoids)"

# Deskripsi satu baris per metode, dipakai di kartu pemilihan metode (Configuration).
METHOD_DESC = {
    "K-Means": "Baseline Lloyd dengan inisialisasi K-Means++.",
    "GA-K-Means": "Populasi matriks centroid; evaluasi dengan decoding (4.4).",
    "SA-K-Means": "Satu solusi centroid dengan Adaptive Step dan jadwal suhu berbasis OFE.",
    "PAM": "Baseline medoid: inisialisasi lalu iterasi SWAP.",
    "GA-K-Medoids": "Populasi himpunan medoid; crossover berbasis irisan, mutasi radius rho.",
    "SA-K-Medoids": "Satu himpunan medoid; tetangga dari radius rho (5.12).",
}

# Label keluarga beserta objective dan arah kebaikan (Brief v3, Bagian 4.3).
FAMILY_LABEL = {"kmeans": "Keluarga K-Means (SSE)", "kmedoids": "Keluarga K-Medoids (total distance)"}
OBJ_LABEL = {"kmeans": "SSE (lebih kecil lebih baik)", "kmedoids": "Total distance (lebih kecil lebih baik)"}

# Warna cluster ramah buta warna, sama untuk ID cluster yang sama di semua halaman (Bagian 4.2).
CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000",
                  "#4C78A8", "#F58518", "#54A24B", "#B279A2", "#9D755D", "#BAB0AC", "#72B7B2", "#EECA3B"]

# Konfigurasi toolbar Plotly: hanya tombol unduh gambar (Bagian 4.4).
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove":
                 ["zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d", "autoScale2d",
                  "resetScale2d", "hoverClosestCartesian", "hoverCompareCartesian", "toggleSpikelines"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}

# Sumber hasil; kedua sumber selalu diberi label dan tidak pernah dicampur (Bagian 2 butir 6).
SRC_SESSION = "Sumber: sesi ini (interaktif)"
SRC_OFFLINE = "Sumber: eksperimen offline (results/)"

# Desimal tetap per metrik (Bagian 4.3).
DEC = {"objective": 4, "obj_mean": 4, "obj_sd": 4, "obj_median": 4, "obj_min": 4, "obj_max": 4,
       "J_star": 4, "silhouette": 3, "ari": 3, "nmi": 3, "dbi": 3, "chi": 1, "A12": 3,
       "median_GA": 4, "median_SA": 4, "H": 3, "z": 3, "U": 1}


# =============================================================================
# BAGIAN 2 — Registri halaman
# Path file halaman dipakai st.navigation (app.py) dan st.page_link antarhalaman.
# =============================================================================
PAGES = {
    "home": ("views/home.py", "Home", ":material/home:"),
    "explorer": ("views/dataset_explorer.py", "Dataset Explorer", ":material/table_view:"),
    "optimal_k": ("views/optimal_k.py", "Optimal K", ":material/target:"),
    "config": ("views/configuration.py", "Clustering Configuration", ":material/tune:"),
    "lab": ("views/optimization_lab.py", "Optimization Lab", ":material/science:"),
    "viz": ("views/cluster_visualization.py", "Cluster Visualization", ":material/scatter_plot:"),
    "compare": ("views/method_comparison.py", "Method Comparison", ":material/compare_arrows:"),
    "sens": ("views/sensitivity.py", "Parameter Sensitivity", ":material/ssid_chart:"),
    "log": ("views/experiment_log.py", "Experiment Log", ":material/history:"),
    "export": ("views/export_report.py", "Export & Report", ":material/download:"),
    "help": ("views/help.py", "Help", ":material/help:"),
}
NAV_SECTIONS = {
    "WORKSPACE": ["home"],
    "PERSIAPAN DATA": ["explorer", "optimal_k"],
    "ANALISIS CLUSTERING": ["config", "lab", "viz", "compare", "sens"],
    "HASIL & BANTUAN": ["log", "export", "help"],
}


def page_path(key: str) -> str:
    """Kembalikan path file halaman dari kunci registri, mis. page_path('lab') -> 'views/optimization_lab.py'."""
    return PAGES[key][0]


def link(key: str, label: str | None = None):
    """Tautan ke halaman lain (st.page_link) dengan label default nama halaman."""
    path, name, icon = PAGES[key]
    st.page_link(path, label=label or name, icon=icon)


# =============================================================================
# BAGIAN 3 — State sesi
# Kunci lama dipertahankan agar perilaku sama dengan versi sebelum redesign.
# =============================================================================
def init_state():
    """Isi nilai awal semua kunci st.session_state yang dipakai aplikasi (dipanggil di setiap halaman)."""
    ss = st.session_state
    ss.setdefault("prep", None)              # PreparedData aktif (clusterlab.data.preprocess)
    ss.setdefault("K", None)                 # K terkonfirmasi untuk semua metode
    ss.setdefault("k_table", None)           # tabel indeks K (clusterlab.kselect.index_table)
    ss.setdefault("k_cons", None)            # hasil konsensus K* (clusterlab.kselect.consensus_k)
    ss.setdefault("run_config", default_run_config())
    ss.setdefault("log", [])                 # catatan run sesi ini (Experiment Log, 12.3)
    ss.setdefault("curves", {})              # run_id -> kurva best-so-far
    ss.setdefault("labels", {})              # run_id -> label cluster
    ss.setdefault("solutions", {})           # run_id -> centroid/medoid
    ss.setdefault("last_batch", [])          # run_id batch terakhir di Optimization Lab
    ss.setdefault("sens_session", None)      # hasil batch sensitivity di aplikasi
    # Kunci UI baru (tidak memengaruhi analisis):
    ss.setdefault("failed_runs", [])         # run yang gagal (error), ditampilkan di Experiment Log
    ss.setdefault("lab_status", "Ready")     # status Optimization Lab: Ready/Running/Completed/Failed
    ss.setdefault("viz_run", None)           # run_id yang dibuka dari Experiment Log


def default_run_config(demo: bool = False) -> dict:
    """Konfigurasi run default (tabel Default GA/SA); demo=True memakai preset Mode Demo (12.7).

    Returns:
        dict dengan kunci methods, mode, budget, seed, reps, stagnation, ga, sa.
    """
    return dict(
        methods=list(config.ALL_METHODS),
        mode="Basic",
        budget=1000 if demo else config.BUDGET_OFE,
        seed=123,
        reps=5 if demo else 1,
        stagnation=True,                    # mode interaktif: aktif secara default (12.5)
        ga=dict(config.GA_DEFAULTS),
        sa=dict(config.SA_DEFAULTS),
    )


# =============================================================================
# BAGIAN 4 — CSS tambahan dan kerangka halaman
# CSS hanya untuk hal yang tidak bisa diatur lewat config.toml (Brief v3, Bagian 5.3).
# Selektor memakai kelas berbasis `key` container (st-key-...) agar tidak bergantung
# pada nama kelas internal Streamlit.
# =============================================================================
def inject_css():
    """Sisipkan CSS tambahan sekali per halaman: lebar konten, tipografi header, badge, kartu khusus."""
    st.markdown(f"""
<style>
/* Lebar konten maksimum ~1280 px dan jarak atas yang lebih ringkas */
.block-container {{ max-width: 1280px; padding-top: 2.2rem; padding-bottom: 3rem; }}
/* Header halaman: breadcrumb, judul, deskripsi, baris konteks */
.cl-crumb {{ font-size: 12.5px; color: {TEXT_SMALL}; letter-spacing: .02em; margin-bottom: 2px; }}
.cl-title {{ font-size: 27px; font-weight: 600; color: {NAVY}; margin: 0 0 4px 0; line-height: 1.25; }}
.cl-desc {{ font-size: 15px; color: {TEXT_2}; margin: 0 0 10px 0; }}
.cl-context {{ font-size: 12.5px; color: {TEXT_SMALL}; border-top: 1px solid {BORDER};
              border-bottom: 1px solid {BORDER}; padding: 7px 0; margin-bottom: 22px; }}
.cl-context b {{ color: {NAVY}; font-weight: 600; }}
.cl-section {{ font-size: 18px; font-weight: 600; color: {NAVY}; margin: 22px 0 8px 0; }}
.cl-small {{ font-size: 12.5px; color: {TEXT_SMALL}; }}
.cl-muted {{ font-size: 14px; color: {TEXT_2}; }}
/* Badge status: latar tipis + teks warna semantik */
.cl-badge {{ display:inline-block; padding: 1px 9px; border-radius: 10px; font-size: 12px;
            font-weight: 600; letter-spacing: .02em; vertical-align: middle; }}
/* Angka kunci di kartu ringkasan */
.cl-kpi-label {{ font-size: 12.5px; color: {TEXT_SMALL}; margin-bottom: 2px; }}
.cl-kpi-value {{ font-size: 22px; font-weight: 600; color: {NAVY}; line-height: 1.2; }}
.cl-kpi-note {{ font-size: 12px; color: {TEXT_SMALL}; }}
.cl-big {{ font-size: 44px; font-weight: 600; color: {BLUE}; line-height: 1.05; }}
/* Nomor langkah workflow */
.cl-step {{ font-size: 13px; font-weight: 600; color: {BLUE}; letter-spacing: .06em; }}
/* Panel hero navy di Home (container dengan key="hero") */
.st-key-hero {{ background: {NAVY}; border-radius: 12px; padding: 34px 36px 26px 36px; }}
.st-key-hero h1, .st-key-hero p {{ color: #FFFFFF; }}
.cl-hero-title {{ font-size: 34px; font-weight: 600; color: #FFFFFF; margin: 0 0 8px 0; }}
.cl-hero-sub {{ font-size: 16px; color: #C9D6E8; max-width: 760px; margin: 0 0 18px 0; }}
.st-key-hero button[kind="secondary"] {{ background: transparent; color: #FFFFFF; border-color: #5D7FA8; }}
/* Kartu metode yang tidak tersedia: diredupkan */
[class*="st-key-mcard-off"] {{ opacity: .55; }}
/* Kartu putih: semua container berbingkai dibuat lewat card(), yang memberi key berawalan "card" */
[class*="st-key-card"], [class*="st-key-mcard"] {{ background: {SURFACE}; }}
/* Sidebar: wordmark dan panel sesi */
.cl-side-label {{ font-size: 11px; letter-spacing: .08em; color: #8EA6C6; margin: 6px 0 4px 0; }}
.cl-side-line {{ font-size: 13px; color: #E6EDF6; margin: 0 0 2px 0; }}
.cl-side-muted {{ font-size: 12px; color: #A9BCD6; }}
</style>""", unsafe_allow_html=True)


_CARD_N = [0]   # penghitung key kartu; direset di awal setiap halaman agar key stabil antar-rerun


def page_setup(title: str = "", icon: str = ""):
    """Kompatibilitas versi lama: inisialisasi state + CSS. set_page_config kini dipanggil sekali di app.py."""
    init_state()
    inject_css()
    _CARD_N[0] = 0


def card(parent=None, key: str | None = None):
    """Kartu putih berbingkai (Brief v3, Bagian 4.4).

    Mengembalikan st.container(border=True) dengan key berawalan "card", sehingga CSS dapat memberi
    latar putih tanpa bergantung pada nama kelas internal Streamlit.

    Contoh:
        with card():
            st.write("isi kartu")
        with card(col):            # kartu di dalam kolom
            ...
    """
    _CARD_N[0] += 1
    return (parent or st).container(border=True, key=key or f"card-{_CARD_N[0]}")


def badge(status: str, text: str | None = None) -> str:
    """HTML badge status (NORMAL/WARNING/BLOCKED atau Ready/Running/Completed/Failed)."""
    bg, fg = _BADGE.get(status, _BADGE["info"])
    return f'<span class="cl-badge" style="background:{bg};color:{fg}">{text or status}</span>'


def header(crumb: str, title: str, desc: str, context: list | None = None):
    """Header halaman seragam (Brief v3, Bagian 5.3).

    Args:
        crumb: breadcrumb, mis. "Analisis Clustering / Method Comparison".
        title: judul halaman.
        desc: satu kalimat tujuan halaman.
        context: daftar teks konteks (dataset, K, sumber, ...); kosong = baris konteks tidak ditampilkan.
    """
    st.markdown(f'<div class="cl-crumb">{crumb}</div><div class="cl-title">{title}</div>'
                f'<div class="cl-desc">{desc}</div>', unsafe_allow_html=True)
    if context:
        st.markdown('<div class="cl-context">' + " &nbsp;·&nbsp; ".join(context) + "</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)


def data_context(prep=None, K=None, source: str | None = None, extra: list | None = None) -> list:
    """Susun item baris konteks dari dataset aktif, K, dan sumber hasil (hanya item yang relevan)."""
    ss = st.session_state
    prep = prep if prep is not None else ss.get("prep")
    items = []
    if prep is not None:
        items += [f"<b>{prep.name}</b>", f"n × p = {prep.n} × {prep.p}",
                  f"skenario {prep.scenario.code}", f"jarak {prep.distance}"]
    if K:
        items.append(f"K = <b>{K}</b>")
    items += extra or []
    if source:
        items.append(source)
    return items


def section(title: str, note: str | None = None):
    """Judul bagian (18 px) dengan catatan kecil opsional di bawahnya."""
    st.markdown(f'<div class="cl-section">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="cl-small" style="margin:-4px 0 8px 0">{note}</div>', unsafe_allow_html=True)


def kpi(label: str, value, note: str | None = None):
    """Angka kunci ringkas (label kecil, nilai besar, catatan opsional) di dalam kolom/kartu."""
    html = f'<div class="cl-kpi-label">{label}</div><div class="cl-kpi-value">{value}</div>'
    if note:
        html += f'<div class="cl-kpi-note">{note}</div>'
    st.markdown(html, unsafe_allow_html=True)


def kpi_row(items: list):
    """Baris kartu angka kunci; items = [(label, nilai, catatan), ...]."""
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        with card(col):
            kpi(*it)


def empty_state(message: str, page_key: str | None = None, label: str | None = None):
    """Empty state: jelaskan apa yang kurang dan beri tautan ke halaman yang memperbaikinya."""
    with card():
        st.markdown(f'<div class="cl-muted">{message}</div>', unsafe_allow_html=True)
        if page_key:
            link(page_key, label)


def show_scenario(scen):
    """Tampilkan skenario S1-S5 beserta status dan pesannya (Tabel 3.1)."""
    fn = {"NORMAL": st.success, "WARNING": st.warning, "BLOCKED": st.error}[scen.status]
    fn(f"**{scen.code} · {scen.status}** — {scen.message}")


def source_note(source: str):
    """Label sumber hasil; untuk sesi interaktif ditambah catatan stagnasi (Brief v3, Bagian 2 butir 6)."""
    if source == SRC_SESSION:
        st.markdown(f'<div class="cl-small">{SRC_SESSION}. Run interaktif dapat memakai stagnation stop dan '
                    'bukan hasil untuk laporan.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="cl-small">{SRC_OFFLINE}. Setiap run GA/SA memakai tepat 5.000 OFE tanpa '
                    'stagnation stop.</div>', unsafe_allow_html=True)


def require_data(need_k: bool = False) -> bool:
    """Cek prasyarat halaman; tampilkan empty state dan kembalikan False bila dataset/K belum ada."""
    ss = st.session_state
    if ss.get("prep") is None:
        empty_state("Belum ada dataset aktif. Pilih dataset dan terapkan preprocessing di Dataset Explorer.",
                    "explorer", "Buka Dataset Explorer")
        return False
    if need_k and not ss.get("K"):
        empty_state("K belum ditetapkan. Tentukan dan konfirmasi K di halaman Optimal K.",
                    "optimal_k", "Buka Optimal K")
        return False
    return True


def sidebar_panel(slot=None):
    """Panel sesi ringkas di bagian bawah sidebar (Brief v3, Bagian 5.2).

    Args:
        slot: placeholder di sidebar (st.sidebar.empty()); bila diberikan, panel ditulis ke sana setelah
              halaman selesai berjalan sehingga angka (mis. jumlah run) selalu terbaru.
    """
    ss = st.session_state
    with (slot.container() if slot is not None else st.sidebar):
        st.markdown('<div class="cl-side-label">SESI AKTIF</div>', unsafe_allow_html=True)
        prep = ss.get("prep")
        if prep is None:
            st.markdown('<div class="cl-side-muted">Belum ada dataset.</div>', unsafe_allow_html=True)
            link("explorer", "Pilih dataset")
        else:
            st.markdown(f'<div class="cl-side-line"><b>{prep.name}</b></div>'
                        f'<div class="cl-side-line">n × p = {prep.n} × {prep.p}</div>'
                        f'<div class="cl-side-line">{prep.scenario.code} · jarak {prep.distance}</div>'
                        f'<div class="cl-side-line">K = {ss.get("K") or "belum ditetapkan"}</div>',
                        unsafe_allow_html=True)
        st.markdown(f'<div class="cl-side-line">Run sesi ini: {len(ss.get("log", []))}</div>',
                    unsafe_allow_html=True)


# =============================================================================
# BAGIAN 5 — Data dan hasil
# Semua angka berasal dari paket clusterlab/; modul ini hanya memanggil dan menyimpan.
# =============================================================================
@st.cache_data(show_spinner=False)
def load_sample(code: str):
    """Muat dataset demonstrasi (clusterlab.data.load_dataset), di-cache per kode."""
    return data.load_dataset(code)


def available_samples() -> dict:
    """Dataset demonstrasi yang tersedia tanpa internet: {kode: nama}."""
    return {c: m["name"] for c, m in data.DATASETS.items() if data.dataset_available(c)}


@st.cache_data(show_spinner=False)
def load_offline(prefix: str):
    """Muat hasil eksperimen offline dari results/ ('main' atau 'sensitivity'); (None, None) bila belum ada."""
    return experiment.load_results(prefix)


def run_and_log(method, prep, K, seed, params, budget, context, callback=None):
    """Jalankan satu metode (clusterlab.experiment.run_method) lalu simpan catatan, kurva, label, solusi ke sesi."""
    res, rec = experiment.run_method(method, prep, K, seed, params, budget, context, callback=callback)
    ss = st.session_state
    ss.log.append(rec)
    ss.curves[rec["run_id"]] = res.curve
    ss.labels[rec["run_id"]] = res.labels
    ss.solutions[rec["run_id"]] = res.solution
    return res, rec


def session_runs() -> pd.DataFrame:
    """Semua run sesi ini sebagai DataFrame, lengkap dengan gap, hit, dan OFE ke Gap <= 1 % (add_gap)."""
    log = st.session_state.get("log", [])
    if not log:
        return pd.DataFrame()
    return experiment.add_gap(pd.DataFrame(log), st.session_state.curves)


def method_params(method: str, cfg: dict) -> dict:
    """Parameter algoritma untuk satu metode dari konfigurasi; stagnasi interaktif bila diaktifkan (12.5)."""
    if method.startswith("GA"):
        p = dict(cfg["ga"])
        p["stagnation"] = config.INTERACTIVE_STAGNATION["ga"] if cfg["stagnation"] else None
        return p
    if method.startswith("SA"):
        p = dict(cfg["sa"])
        p["stagnation"] = config.INTERACTIVE_STAGNATION["sa"] if cfg["stagnation"] else None
        return p
    return {}


def run_status(stop_reason: str) -> str:
    """Status run untuk Experiment Log, diturunkan dari alasan berhenti yang tersimpan."""
    return {"budget": "Completed (budget)", "stagnasi": "Completed (stagnasi)",
            "konvergen": "Completed (konvergen)"}.get(str(stop_reason), f"Completed ({stop_reason})")


def params_text(rec) -> str:
    """Teks JSON parameter yang rapi untuk ditampilkan (kembalikan apa adanya bila bukan JSON)."""
    try:
        return json.dumps(json.loads(rec), indent=1)
    except Exception:  # noqa: BLE001
        return str(rec)


# =============================================================================
# BAGIAN 6 — Tabel berformat
# Angka rata kanan dengan desimal tetap; nilai yang tidak berlaku diberi alasan, bukan 0/kosong
# (Brief v3, Bagian 4.3 dan 7 butir 4).
# =============================================================================
def fmt_p(p) -> str:
    """Format p-value: 4 desimal atau '< 0.0001'."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def fmt_ofe(x) -> str:
    """Format OFE dengan pemisah ribuan (5,000)."""
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{int(round(x)):,}"


def na_reason(col: str, distance: str | None = None, has_label: bool = True) -> str:
    """Teks pengganti NaN sesuai alasannya: Gower (DBI/CHI), tanpa label (ARI/NMI), atau tidak tercapai."""
    if col in ("dbi", "chi") and distance == "gower":
        return "tidak berlaku (Gower)"
    if col in ("ari", "nmi") and not has_label:
        return "tanpa label"
    if col.startswith("ofe_to_gap"):
        return "tidak tercapai"
    return "—"


def show_table(df: pd.DataFrame, distance: str | None = None, has_label: bool = True,
               rename: dict | None = None, height: int | None = None):
    """Tampilkan DataFrame dengan format angka seragam dan alasan untuk nilai yang tidak berlaku.

    Kolom dikenali dari namanya: objective/obj_* (4 desimal), silhouette/ari/nmi/dbi (3), gap* (3 + %),
    hit_rate (persen), runtime* (2 + s), ofe* (ribuan), p* (fmt_p). Kolom lain ditampilkan apa adanya.
    """
    if df is None or df.empty:
        st.markdown('<div class="cl-small">Tidak ada data.</div>', unsafe_allow_html=True)
        return
    sty = df.style
    num_cols = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        num_cols.append(c)
        na = na_reason(c, distance, has_label)
        if c.startswith("p") and (c == "p" or c.startswith("p_")):
            sty = sty.format(fmt_p, subset=[c])
        elif c.startswith("gap"):
            sty = sty.format("{:.3f} %", subset=[c], na_rep=na)
        elif c in ("hit_rate", "HR_GA", "HR_SA"):
            sty = sty.format(lambda v: "—" if pd.isna(v) else f"{v * 100:.0f} %", subset=[c])
        elif c.startswith("runtime") or c == "metric_time":
            sty = sty.format("{:.2f} s", subset=[c], na_rep=na)
        elif c.startswith("ofe") or c in ("budget", "iterations"):
            sty = sty.format(fmt_ofe, subset=[c])
        elif c in DEC:
            sty = sty.format(f"{{:.{DEC[c]}f}}", subset=[c], na_rep=na)
        elif c in ("n", "p", "K", "seed", "n_run", "min_cluster_size", "level"):
            sty = sty.format(lambda v: "—" if pd.isna(v) else (f"{v:g}"), subset=[c])
        else:
            sty = sty.format("{:.4f}", subset=[c], na_rep=na)
    if num_cols:
        sty = sty.set_properties(subset=num_cols, **{"text-align": "right"})
    if rename:
        sty = sty.relabel_index([rename.get(c, c) for c in df.columns], axis=1)
    kw = dict(hide_index=True, width="stretch")
    if height:
        kw["height"] = height
    st.dataframe(sty, **kw)


# =============================================================================
# BAGIAN 7 — Grafik
# Template Plotly tunggal: latar putih, grid tipis, legenda di bawah, judul sumbu bersatuan.
# =============================================================================
pio.templates["clusterlab"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=NAVY),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    colorway=[PALETTE[m] for m in METHOD_ORDER],
    # automargin: ruang label sumbu diperluas otomatis agar label tick tidak terpotong.
    xaxis=dict(showgrid=False, linecolor=BORDER, ticks="outside", tickcolor=BORDER, zeroline=False, automargin=True,
               title_standoff=8),
    yaxis=dict(gridcolor="#EEF2F7", linecolor=BORDER, zeroline=False, automargin=True, title_standoff=8,
               exponentformat="none", separatethousands=True),   # angka penuh, bukan notasi "11.59k"
    legend=dict(orientation="h", y=-0.22, x=0, title_text=""),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font_color=NAVY),
))
pio.templates.default = "clusterlab"

CHART_H = 340   # tinggi standar grafik dalam satu baris


def fig_layout(fig, h: int = CHART_H, title: str | None = None):
    """Terapkan tinggi, margin, dan judul seragam ke figure Plotly."""
    fig.update_layout(template="clusterlab", height=h, title=dict(text=title, font=dict(size=14), x=0, y=0.98)
                      if title else None, margin=dict(l=10, r=10, t=44 if title else 12, b=10))
    return fig


def chart(fig):
    """Tampilkan figure Plotly dengan lebar penuh dan toolbar hanya untuk unduh."""
    # theme=None: pakai template "clusterlab", bukan tema bawaan Streamlit yang menimpa warna latar.
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)


def convergence_figure(runs: pd.DataFrame, curves: dict, relative: bool = True, title=None, band: bool = False):
    """Kurva best-so-far terhadap OFE: median per metode metaheuristik, opsional pita IQR.

    Gap dihitung terhadap J* masing-masing keluarga (kolom J_star dari add_gap). Baseline tidak
    digambar karena tidak memakai budget OFE.
    """
    fig = go.Figure()
    for m in METHOD_ORDER:
        g = runs[runs["method"] == m]
        ids = [r for r in g["run_id"] if r in curves and curves[r] is not None and len(curves[r])]
        if not ids or m not in config.METAHEURISTICS:
            continue
        L = min(len(curves[r]) for r in ids)
        M = np.vstack([np.asarray(curves[r][:L], float) for r in ids])
        if relative:
            J = g["J_star"].iloc[0] if "J_star" in g else M.min()
            M = 100 * (M - J) / J
        x = np.arange(1, L + 1) * config.CURVE_STEP
        col = PALETTE.get(m)
        if band and len(ids) > 1:
            q1, q3 = np.percentile(M, 25, 0), np.percentile(M, 75, 0)
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[q3, q1[::-1]], fill="toself", line=dict(width=0),
                                     fillcolor=col, opacity=0.15, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=np.median(M, 0), name=f"{m} (n={len(ids)})", line=dict(color=col, width=2)))
    fig.update_xaxes(title="OFE (skala log)", type="log")
    fig.update_yaxes(title="Gap terhadap J* (%)" if relative else "best-so-far objective")
    return fig_layout(fig, title=title)


def boxplot_figure(runs: pd.DataFrame, y: str = "objective", title=None, ylabel: str | None = None):
    """Boxplot satu metrik per metode (dengan titik run); dipakai per keluarga, tidak pernah lintas keluarga."""
    meths = [m for m in METHOD_ORDER if m in runs["method"].unique()]
    fig = px.box(runs, x="method", y=y, color="method", points="all", category_orders={"method": meths},
                 color_discrete_map=PALETTE)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=ylabel or y)
    return fig_layout(fig, title=title)


def cluster_color_map(labels) -> dict:
    """Peta warna cluster {'0': warna, ...}; ID yang sama selalu warna yang sama (Bagian 4.2)."""
    return {str(k): CLUSTER_COLORS[int(k) % len(CLUSTER_COLORS)] for k in sorted(set(int(v) for v in labels))}


def embed_2d(prep):
    """Proyeksi 2D untuk visualisasi: PCA (data numerik) atau MDS klasik dari matriks Gower (data campuran).

    Returns:
        (Z n x 2, rasio varians terjelaskan atau None, nama metode proyeksi)
    """
    if prep.X is not None:
        from sklearn.decomposition import PCA
        pca = PCA(2).fit(prep.X)
        return pca.transform(prep.X), pca.explained_variance_ratio_, "PCA"
    from scipy.sparse.linalg import eigsh
    D2 = prep.D.astype(float) ** 2
    rm = D2.mean(1, keepdims=True)
    B = -0.5 * (D2 - rm - rm.T + D2.mean())          # pemusatan ganda tanpa perkalian matriks n x n
    vals, vecs = eigsh(B, k=2, which="LA")
    idx = np.argsort(vals)[::-1]
    vals, vecs = vals[idx], vecs[:, idx]
    Z = vecs * np.sqrt(np.maximum(vals, 0))
    return Z, None, "MDS klasik (Gower)"
