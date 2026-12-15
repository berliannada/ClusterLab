"""ClusterLab — titik masuk aplikasi Streamlit (application shell).

Tujuan: mengatur konfigurasi halaman, tema tambahan, sidebar navy, dan navigasi berkelompok,
lalu menjalankan halaman yang dipilih pengguna.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 5.1 (navigasi), 5.2 (sidebar), 5.3 (pola halaman).

Isi file:
    BAGIAN 1  Konfigurasi halaman dan state
    BAGIAN 2  Wordmark sidebar
    BAGIAN 3  Navigasi berkelompok (st.navigation)
    BAGIAN 4  Panel sesi di sidebar dan menjalankan halaman

State sesi: membaca prep, K, log (panel sesi); inisialisasi semua kunci lewat ui_common.init_state().

Jalankan:  streamlit run app.py
"""
import os

import streamlit as st

from ui_common import NAV_SECTIONS, PAGES, init_state, inject_css, sidebar_panel

ROOT = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# BAGIAN 1 — Konfigurasi halaman dan state
# set_page_config hanya boleh dipanggil sekali, jadi diletakkan di sini, bukan di tiap halaman.
# =============================================================================
st.set_page_config(page_title="ClusterLab", page_icon=os.path.join(ROOT, "assets", "icon.svg"), layout="wide")
init_state()
inject_css()

# =============================================================================
# BAGIAN 2 — Wordmark sidebar
# st.logo menaruh wordmark di atas navigasi. Subjudul ditambahkan lewat CSS ::after pada header
# sidebar, karena st.logo hanya menerima gambar (satu-satunya selektor data-testid di aplikasi ini).
# =============================================================================
st.logo(os.path.join(ROOT, "assets", "wordmark.svg"), size="large",
        icon_image=os.path.join(ROOT, "assets", "icon.svg"))
st.markdown("""<style>
[data-testid="stSidebarHeader"] { flex-wrap: wrap; height: auto; padding-bottom: 6px; }
[data-testid="stSidebarHeader"] > div:first-child { flex: 1 1 0; min-width: 0; }
[data-testid="stSidebarHeader"]::after { content: "Metaheuristic Clustering Optimization Studio"; order: 3;
  flex-basis: 100%; font-size: 11.5px; color: #A9BCD6; margin-top: 2px; letter-spacing: .01em; }
</style>""", unsafe_allow_html=True)

# =============================================================================
# BAGIAN 3 — Navigasi berkelompok
# st.navigation menggantikan deteksi otomatis folder pages/: kelompok dan penanda halaman aktif
# ditangani Streamlit secara native. Halaman disimpan di folder views/, satu file per halaman.
# =============================================================================
nav = {section: [st.Page(PAGES[k][0], title=PAGES[k][1], icon=PAGES[k][2], default=(k == "home"))
                 for k in keys]
       for section, keys in NAV_SECTIONS.items()}
page = st.navigation(nav, position="sidebar")

# =============================================================================
# BAGIAN 4 — Panel sesi dan menjalankan halaman
# =============================================================================
# Panel ditulis setelah halaman berjalan (di dalam finally, juga saat halaman memanggil st.stop) agar
# jumlah run dan dataset aktif selalu mencerminkan aksi terakhir pengguna.
slot = st.sidebar.empty()
try:
    page.run()
finally:
    sidebar_panel(slot)
