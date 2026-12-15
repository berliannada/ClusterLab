"""Halaman Home — orientasi pengguna dan titik mulai alur kerja ClusterLab.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.1; Rancangan Revisi 5 Bagian 12.7 (Mode Demo).

Isi file:
    BAGIAN 1  Setup halaman
    BAGIAN 2  Panel hero (judul, penjelasan, tombol Mulai analisis dan Mode Demo)
    BAGIAN 3  Angka ringkas dari state nyata
    BAGIAN 4  Alur kerja 01-06 dengan penanda langkah selesai
    BAGIAN 5  Run terakhir (hanya bila ada)
    BAGIAN 6  Ketersediaan dataset

State sesi: membaca prep, K, log; menulis prep, k_table, k_cons, K, run_config, demo_autorun (Mode Demo).
"""
import pandas as pd
import streamlit as st

from clusterlab import config, data, kselect
from ui_common import (PAGES, available_samples, badge, card, default_run_config, kpi_row, link, page_path,
                       page_setup, section, show_table)

# =============================================================================
# BAGIAN 1 — Setup halaman
# =============================================================================
page_setup()
ss = st.session_state

# =============================================================================
# BAGIAN 2 — Panel hero
# Container ber-key "hero" diberi latar navy lewat CSS (ui_common.inject_css).
# =============================================================================
with st.container(key="hero"):
    st.markdown('<div class="cl-hero-title">Explore. Optimize. Compare.</div>'
                '<div class="cl-hero-sub">ClusterLab membandingkan K-Means, PAM (K-Medoids), serta varian Genetic '
                'Algorithm dan Simulated Annealing pada dataset, preprocessing, dan K yang sama, dengan budget '
                f'{config.BUDGET_OFE:,} objective function evaluations per run.</div>', unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.1, 1.3, 4])
    if b1.button("Mulai analisis", type="primary"):
        st.switch_page(page_path("explorer"))
    demo = b2.button("Jalankan Mode Demo", help="Seeds (atau Iris bila Seeds belum diunduh), 5 repetisi, "
                                                "budget 1.000 OFE, stagnation stop aktif.")

if demo:
    # Mode Demo (12.7): siapkan dataset, tetapkan K* dengan aturan 6.3, lalu jalankan otomatis di Lab.
    code = "D5" if data.dataset_available("D5") else "D4"
    with st.spinner("Menyiapkan dataset dan menentukan K*..."):
        prep = data.prepare_dataset(code)
        tab, cons = kselect.select_k(prep)
    ss.prep, ss.k_table, ss.k_cons, ss.K = prep, tab, cons, cons["K_star"]
    ss.run_config = default_run_config(demo=True)
    ss.demo_autorun = True
    st.switch_page(page_path("lab"))

# =============================================================================
# BAGIAN 3 — Angka ringkas (hanya dari state nyata, Brief v3 Bagian 6.1)
# =============================================================================
st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
prep = ss.get("prep")
kpi_row([
    ("Dataset tersedia", f"{len(available_samples())} dari {len(data.DATASETS)}", "tanpa internet"),
    ("Metode clustering", f"{len(config.ALL_METHODS)}", "2 keluarga × 3 metode"),
    ("Run di sesi ini", f"{len(ss.log)}", "interaktif"),
    ("Dataset aktif", prep.name if prep is not None else "belum ada",
     f"K = {ss.K}" if prep is not None and ss.K else None),
])

# =============================================================================
# BAGIAN 4 — Alur kerja 01-06
# Penanda selesai diturunkan dari state: dataset dimuat, K dikonfirmasi, run tersedia.
# =============================================================================
section("Alur kerja", "Ikuti langkah berurutan; setiap langkah memakai hasil langkah sebelumnya.")
has_runs = len(ss.log) > 0
steps = [
    ("01", "explorer", "Pilih dataset, konfirmasi tipe dan peran variabel, terapkan preprocessing.", prep is not None),
    ("02", "optimal_k", "Hitung Elbow, Silhouette, DBI; tetapkan K* tanpa label.", bool(ss.K)),
    ("03", "config", "Pilih metode, budget OFE, seed, repetisi, dan parameter GA/SA.", bool(ss.K) and has_runs),
    ("04", "lab", "Jalankan metode dan pantau OFE serta konvergensi.", has_runs),
    ("05", "viz", "Telaah partisi satu run: proyeksi 2D, ukuran, dan profil cluster.", has_runs),
    ("06", "compare", "Bandingkan metode di dalam keluarga dengan uji statistik.", has_runs),
]
for row in (steps[:3], steps[3:]):
    cols = st.columns(3)
    for col, (num, key, desc, done) in zip(cols, row):
        with card(col):
            st.markdown(f'<span class="cl-step">{num}</span> &nbsp;' + (badge("Completed", "selesai") if done else ""),
                        unsafe_allow_html=True)
            st.markdown(f"**{PAGES[key][1]}**")
            st.markdown(f'<div class="cl-small" style="min-height:38px">{desc}</div>', unsafe_allow_html=True)
            link(key, "Buka")

# =============================================================================
# BAGIAN 5 — Run terakhir (hanya bila sudah ada run)
# =============================================================================
if has_runs:
    section("Run terakhir", "Lima run terbaru di sesi ini.")
    recent = pd.DataFrame(ss.log[-5:][::-1])[["timestamp", "dataset", "method", "K", "seed", "objective", "ofe",
                                                  "runtime", "stop_reason"]]
    show_table(recent.rename(columns={"timestamp": "waktu", "method": "metode", "stop_reason": "alasan berhenti"}))
    link("log", "Lihat semua di Experiment Log")

# =============================================================================
# BAGIAN 6 — Ketersediaan dataset
# =============================================================================
with st.expander("Ketersediaan dataset demonstrasi"):
    for code, meta in data.DATASETS.items():
        ok = data.dataset_available(code)
        st.markdown(f"{badge('NORMAL', 'tersedia') if ok else badge('Ready', 'belum ada')} &nbsp; "
                    f"**{code}** · {meta['name']} ({meta['kind']})", unsafe_allow_html=True)
    st.markdown('<div class="cl-small">Dataset yang belum ada dapat diunduh dengan '
                '<code>python scripts/download_data.py</code>, atau diubah dari file mentah UCI dengan '
                '<code>python scripts/convert_uci_txt.py</code>.</div>', unsafe_allow_html=True)
