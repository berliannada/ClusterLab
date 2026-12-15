"""Halaman Optimal K — menetapkan K sebelum optimisasi, tanpa memakai label.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.3; Rancangan Revisi 5 Bab 6 dan prosedur 6.3
(persamaan 6.1-6.2: kandidat per indeks dan aturan konsensus).

Isi file:
    BAGIAN 1  Setup halaman, header, dan penjelasan
    BAGIAN 2  Kontrol (mode, rentang K, hitung indeks)
    BAGIAN 3  Tiga grafik indeks dengan penanda K rekomendasi
    BAGIAN 4  Panel rekomendasi K* dan tabel indeks
    BAGIAN 5  Konfirmasi K dan langkah berikutnya

State sesi: membaca prep, k_table, K; menulis k_table, k_cons, K.
"""
import plotly.graph_objects as go
import streamlit as st

from clusterlab import data, kselect
from ui_common import (BLUE, ERROR, badge, card, chart, data_context, fig_layout, header, link, page_setup,
                       require_data, section, show_table)

# =============================================================================
# BAGIAN 1 — Setup halaman, header, dan penjelasan
# =============================================================================
page_setup()
ss = st.session_state
header("Persiapan Data / Optimal K", "Optimal K",
       "Tentukan jumlah cluster dari indeks internal sebelum metode apa pun dijalankan.",
       data_context(K=ss.K))
if not require_data():
    st.stop()
prep = ss.prep
st.info("K ditetapkan sebelum optimisasi dan dipakai oleh semua metode. Label tidak digunakan; "
        "rekomendasi K* memakai konsensus Elbow (Kneedle), Silhouette, dan DBI (prosedur 6.3).")

# =============================================================================
# BAGIAN 2 — Kontrol
# Pada jalur Gower, DBI tidak dihitung karena memerlukan centroid (rata-rata tidak bermakna).
# =============================================================================
with card():
    c1, c2, c3 = st.columns([1.3, 1.6, 0.8], vertical_alignment="bottom")
    mode = c1.radio("Mode", ["Automatic Multi-Index", "Manual Index"], horizontal=True)
    kmax_allowed = min(15, prep.n - 1)
    k_lo, k_hi = c2.slider("Rentang K", 2, kmax_allowed, (2, min(10, kmax_allowed)))
    compute = c3.button("Hitung indeks", width="stretch")
    idx_opts = ["Elbow (Kneedle)", "Silhouette"] + (["DBI"] if prep.distance == "euclidean" else [])
    chosen = idx_opts if mode.startswith("Auto") else st.multiselect("Indeks yang dipakai", idx_opts, default=idx_opts, placeholder="Pilih indeks")
    if prep.distance == "gower":
        st.markdown('<div class="cl-small">Jalur Gower: DBI tidak dihitung karena memerlukan centroid. '
                    'Elbow memakai kurva total distance PAM.</div>', unsafe_allow_html=True)

if compute:
    with st.spinner("Menghitung indeks untuk setiap K..."):
        ss.k_table = kselect.index_table(prep, range(k_lo, k_hi + 1))

tab = ss.get("k_table")
if tab is None or not len(tab):
    st.markdown('<div class="cl-muted">Klik <b>Hitung indeks</b> untuk menampilkan grafik dan rekomendasi.</div>',
                unsafe_allow_html=True)
    st.stop()

# Konsensus dihitung oleh clusterlab.kselect.consensus_k (persamaan 6.2).
cons = kselect.consensus_k(tab, use=chosen)
ss.k_cons = cons

# =============================================================================
# BAGIAN 3 — Tiga grafik indeks
# Ukuran sama dalam satu baris; garis putus-putus menandai K rekomendasi di semua grafik.
# =============================================================================
panels = [("W", "Elbow: " + ("WCSS" if prep.distance == "euclidean" else "total distance"), "lebih kecil lebih baik"),
          ("silhouette", "Silhouette", "lebih besar lebih baik"),
          ("dbi", "Davies-Bouldin Index", "lebih kecil lebih baik")]
cols = st.columns(3)
for col, (key, title, direction) in zip(cols, panels):
    with card(col):
        if key == "dbi" and ("DBI" not in chosen or tab["dbi"].isna().all()):
            st.markdown(f"**{title}**")
            st.markdown('<div class="cl-small" style="height:250px">Tidak berlaku: '
                        + ("jarak Gower tidak memiliki centroid." if prep.distance == "gower" else "tidak dipilih pada mode Manual.")
                        + "</div>", unsafe_allow_html=True)
            continue
        fig = go.Figure(go.Scatter(x=tab["K"], y=tab[key], mode="lines+markers", line=dict(color=BLUE, width=2),
                                   marker=dict(size=7), hovertemplate="K = %{x}<br>%{y:.4f}<extra></extra>"))
        fig.add_vline(x=cons["K_star"], line_dash="dash", line_color=ERROR, line_width=1)
        fig.update_xaxes(title="K", dtick=1)
        fig.update_yaxes(title=direction)
        chart(fig_layout(fig, h=280, title=title))

# =============================================================================
# BAGIAN 4 — Rekomendasi K* dan tabel indeks
# =============================================================================
c1, c2 = st.columns([1, 2])
with card(c1):
    st.markdown('<div class="cl-kpi-label">Rekomendasi K*</div>'
                f'<div class="cl-big">{cons["K_star"]}</div>'
                f'<div class="cl-small">aturan: {cons["rule"]}</div>', unsafe_allow_html=True)
with card(c2):
    st.markdown("**Kandidat per indeks**")
    for k, v in cons["candidates"].items():
        st.markdown(f"- {k}: K = **{v}**")
    if len(set(cons["candidates"].values())) > 1:
        st.warning("Indeks tidak sepakat. K* mengikuti aturan konsensus 6.3 (modus; bila seri, Silhouette tertinggi). "
                   "Anda tetap boleh memilih K lain secara sadar.")
with st.expander("Tabel nilai indeks per K"):
    show_table(tab.rename(columns={"W": "W (elbow)"}), distance=prep.distance)

# =============================================================================
# BAGIAN 5 — Konfirmasi K
# =============================================================================
section("Konfirmasi K")
with card():
    c1, c2, c3 = st.columns([1, 1, 1.2], vertical_alignment="bottom")
    K = c1.number_input("K yang dipakai", 2, 15, int(cons["K_star"]), help="Rentang valid 2-15 dan K < n (3.7).")
    stt = data.limit_status("K", K)
    if K >= prep.n:
        stt = "BLOCKED"
    c2.markdown(f"Status K &nbsp;{badge(stt)}", unsafe_allow_html=True)
    if c3.button("Konfirmasi K", type="primary", disabled=stt == "BLOCKED", width="stretch"):
        ss.K = int(K)
    if ss.get("K"):
        st.success(f"K = {ss.K} ditetapkan untuk seluruh metode.")
        link("config", "Lanjut ke Clustering Configuration")
