"""Halaman Parameter Sensitivity — pengaruh satu parameter GA/SA dengan parameter lain tetap default (OFAT).

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.8; Rancangan Revisi 5 Bab 8 (Tabel 8.1-8.2:
level sensitivitas, kolom tengah = default, tanpa stagnation stop).

Isi file:
    BAGIAN 1  Setup halaman dan sumber hasil
    BAGIAN 2  Kontrol batch di aplikasi (hanya pada sumber batch)
    BAGIAN 3  Pemilihan metode dan faktor
    BAGIAN 4  Grafik respons dan boxplot untuk satu faktor
    BAGIAN 5  Tabel ringkasan

State sesi: membaca prep, K, sens_session; menulis sens_session. Hasil offline dari results/sensitivity_*.
"""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clusterlab import config, experiment, stats
from ui_common import (PALETTE, SRC_OFFLINE, card, chart, data_context, empty_state, fig_layout, fmt_p, header,
                       load_offline, page_setup, section, show_table)

# =============================================================================
# BAGIAN 1 — Setup halaman dan sumber hasil
# =============================================================================
page_setup()
ss = st.session_state
header("Analisis Clustering / Parameter Sensitivity", "Parameter Sensitivity",
       "Lihat pengaruh satu parameter GA/SA terhadap hasil, dengan parameter lain tetap pada nilai default.")
off, _ = load_offline("sensitivity")
SRC_BATCH = "Batch kecil di aplikasi (sesi ini)"
sources = ([SRC_OFFLINE] if off is not None else []) + [SRC_BATCH]
src = st.radio("Sumber hasil", sources, horizontal=True)
st.markdown('<div class="cl-small">OFAT: satu faktor divariasikan pada tiga level (kolom tengah = default), faktor lain '
            'tetap default, tanpa stagnation stop. OFAT tidak menguji interaksi antarparameter.</div>',
            unsafe_allow_html=True)

# =============================================================================
# BAGIAN 2 — Kontrol batch di aplikasi
# Level diambil langsung dari config.SENSITIVITY_LEVELS (read-only) agar tidak berbeda dari rancangan.
# =============================================================================
if src == SRC_BATCH:
    if ss.get("prep") is None or not ss.get("K"):
        empty_state("Tetapkan dataset dan K terlebih dahulu untuk menjalankan batch sensitivity.", "optimal_k",
                    "Buka Optimal K")
        st.stop()
    prep, K = ss.prep, ss.K
    st.markdown('<div class="cl-context">' + " &nbsp;·&nbsp; ".join(data_context(K=K)) + "</div>", unsafe_allow_html=True)
    meths = [m for m in config.METAHEURISTICS if m in prep.scenario.methods]
    with card():
        c1, c2, c3, c4, c5 = st.columns([1.2, 1.4, 0.8, 0.9, 0.9], vertical_alignment="bottom")
        m_sel = c1.selectbox("Algoritma", meths)
        f_sel = c2.selectbox("Faktor", list(config.SENSITIVITY_LEVELS[m_sel]), format_func=config.PARAM_LABELS.get)
        reps = c3.number_input("Repetisi/level", 2, 10, 3)
        budget = c4.number_input("Budget OFE", 500, 5000, 2000, step=500)
        run = c5.button("Jalankan", type="primary", width="stretch")
        lv = config.SENSITIVITY_LEVELS[m_sel][f_sel]
        st.markdown(f'<div class="cl-small">Level: {lv[0]} / <b>{lv[1]} (default)</b> / {lv[2]} · total {3 * reps} run</div>',
                    unsafe_allow_html=True)
    if run:
        bar = st.progress(0.0, text="Menjalankan batch sensitivity...")
        runs, _ = experiment.run_sensitivity(prep, K, reps=int(reps), budget=int(budget),
                                             levels={m_sel: {f_sel: lv}}, progress=lambda i, n: bar.progress(i / n))
        ss.sens_session = runs
    sruns = ss.get("sens_session")
    if sruns is None:
        st.markdown('<div class="cl-muted">Belum ada hasil batch. Atur faktor lalu klik <b>Jalankan</b>.</div>',
                    unsafe_allow_html=True)
        st.stop()
else:
    sruns = off

# =============================================================================
# BAGIAN 3 — Pemilihan metode dan faktor (satu faktor ditampilkan sekali waktu)
# =============================================================================
section("Hasil")
c1, c2 = st.columns(2)
meth = c1.selectbox("Metode", sorted(sruns["method"].unique()))
sub = sruns[sruns["method"] == meth]
factors = list(sub["factor"].unique())
fac = c2.selectbox("Faktor", factors, format_func=lambda f: config.PARAM_LABELS.get(f, f))
summ = stats.sensitivity_summary(sub)   # clusterlab.stats.sensitivity_summary (Kruskal-Wallis antarlevel)
s = summ[summ["factor"] == fac].sort_values("level")
g = sub[sub["factor"] == fac]

# =============================================================================
# BAGIAN 4 — Grafik respons dan boxplot
# =============================================================================
st.markdown(f"**{config.PARAM_LABELS.get(fac, fac)}** &nbsp;<span class='cl-small'>Kruskal-Wallis antarlevel: "
            f"p = {fmt_p(s['p_kruskal'].iloc[0])} · n = {int(s['n_run'].iloc[0])} run per level</span>",
            unsafe_allow_html=True)
col = PALETTE.get(meth, "#2864A5")
lv_lab = [f"{v:g}" + (" (default)" if d else "") for v, d in zip(s["level"], s["is_default"])]
c1, c2 = st.columns(2)
with card(c1):
    fig = go.Figure(go.Scatter(x=lv_lab, y=s["obj_mean"], mode="lines+markers", line=dict(color=col, width=2),
                               error_y=dict(type="data", array=s["obj_sd"].fillna(0), color=col)))
    fig.update_xaxes(title="level", type="category")
    fig.update_yaxes(title="objective (mean ± SD)")
    chart(fig_layout(fig, title="Respons rata-rata (lebih kecil lebih baik)"))
with card(c2):
    lab_map = {v: l for v, l in zip(s["level"], lv_lab)}
    fig2 = px.box(g.assign(level_lab=g["level"].map(lab_map)), x="level_lab", y="objective", points="all",
                  category_orders={"level_lab": lv_lab}, color_discrete_sequence=[col])
    fig2.update_xaxes(title="level", type="category", categoryorder="array", categoryarray=lv_lab,
                      tickmode="array", tickvals=lv_lab, ticktext=lv_lab)
    fig2.update_yaxes(title="objective")
    chart(fig_layout(fig2, title="Sebaran per level"))

# =============================================================================
# BAGIAN 5 — Tabel ringkasan
# =============================================================================
with st.expander("Tabel ringkasan semua faktor untuk metode ini"):
    show_table(summ.drop(columns=["method"]))
