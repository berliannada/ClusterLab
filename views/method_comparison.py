"""Halaman Method Comparison — membandingkan metode di dalam setiap keluarga dengan statistik yang jujur.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.7 dan 7; Rancangan Revisi 5 Bagian 7.3
(gap 7.1, hit rate 7.2) dan 7.4 (Kruskal-Wallis + Dunn-Holm, Wilcoxon + A12 7.3, Fisher, Holm).

Isi file:
    BAGIAN 1  Setup halaman, sumber hasil, dan dataset
    BAGIAN 2  Pemilih keluarga (semua tampilan di bawahnya hanya satu keluarga)
    BAGIAN 3  Hasil kunci per metode (median objective, gap, hit rate, OFE ke Gap <= 1 %, n)
    BAGIAN 4  Tab: kualitas objective, konvergensi, metrik validasi, uji statistik
    BAGIAN 5  Tabel ringkasan lengkap

State sesi: membaca log, curves (sumber sesi); hasil offline dibaca dari results/ (load_offline).
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from clusterlab import config, stats
from ui_common import (FAMILY_LABEL, METHOD_LONG, OBJ_LABEL, PALETTE, SRC_OFFLINE, SRC_SESSION, boxplot_figure, card,
                       chart, convergence_figure, empty_state, fig_layout, fmt_ofe, header, kpi, load_offline,
                       page_setup, section, session_runs, show_table, source_note)

# =============================================================================
# BAGIAN 1 — Setup halaman, sumber hasil, dan dataset
# Hasil sesi (interaktif, bisa memakai stagnasi) dan hasil offline (laporan) tidak pernah dicampur:
# pengguna memilih satu sumber, dan semua tabel/uji di halaman ini hanya memakai sumber itu.
# =============================================================================
page_setup()
ss = st.session_state
header("Analisis Clustering / Method Comparison", "Method Comparison",
       "Bandingkan kualitas, stabilitas, dan konvergensi metode di dalam keluarga yang sama.")

off_runs, off_curves = load_offline("main")
sources = ([SRC_OFFLINE] if off_runs is not None else []) + [SRC_SESSION]
c1, c2 = st.columns([1.4, 1])
src = c1.radio("Sumber hasil", sources, horizontal=True)
if src == SRC_SESSION:
    runs_all, curves = session_runs(), ss.curves
    if runs_all.empty:
        empty_state("Belum ada run di sesi ini. Jalankan metode di Optimization Lab, atau jalankan experiment_runner.py "
                    "untuk hasil offline.", "lab", "Buka Optimization Lab")
        st.stop()
    # Run interaktif diperlakukan sebagai satu kelompok perbandingan (konteks 'eksperimen' hanya untuk fungsi stats).
    runs_all = runs_all.assign(context="eksperimen")
else:
    runs_all, curves = off_runs.copy(), off_curves
codes = sorted(runs_all["dataset"].astype(str).unique())
ds = c2.selectbox("Dataset", codes)
source_note(src)
r = runs_all[(runs_all["dataset"].astype(str) == ds) & (runs_all["context"] == "eksperimen")]
distance = str(r["distance"].iloc[0])
has_label = r["ari"].notna().any()
st.markdown(f'<div class="cl-context">dataset <b>{ds}</b> · K = <b>{int(r["K"].iloc[0])}</b> · jarak {distance} · '
            f'{r["method"].nunique()} metode · {len(r)} run</div>', unsafe_allow_html=True)

# =============================================================================
# BAGIAN 2 — Pemilih keluarga
# SSE dan total distance adalah objective berbeda, jadi tidak pernah diranking atau digambar bersama.
# =============================================================================
fams = [f for f in ("kmeans", "kmedoids") if (r["family"] == f).any()]
fam = st.segmented_control("Keluarga", fams, default=fams[0], format_func=FAMILY_LABEL.get) or fams[0]
rf = r[r["family"] == fam]
summ = stats.summary_table(rf)
order = [m for m in (config.KMEANS_FAMILY if fam == "kmeans" else config.KMEDOIDS_FAMILY) if m in summ["method"].values]
summ = summ.set_index("method").loc[order].reset_index()

# =============================================================================
# BAGIAN 3 — Hasil kunci per metode
# Semua nilai dari clusterlab.stats.summary_table; n ditampilkan di setiap kartu.
# =============================================================================
section(f"Hasil kunci · {FAMILY_LABEL[fam]}", f"Objective: {OBJ_LABEL[fam]}. Gap dan hit rate terhadap J* keluarga ini.")
cols = st.columns(len(summ))
for col, row in zip(cols, summ.itertuples()):
    with card(col):
        st.markdown(f'<div style="border-left:4px solid {PALETTE[row.method]};padding-left:8px">'
                    f'<b>{METHOD_LONG[row.method]}</b> <span class="cl-small">n = {row.n_run}</span></div>',
                    unsafe_allow_html=True)
        kpi("Median objective", f"{row.obj_median:,.4f}")
        conv = getattr(row, "ofe_to_gap1_median", np.nan)
        st.markdown(f'<div class="cl-small">gap rata-rata {row.gap_mean:.3f} % · hit rate {row.hit_rate * 100:.0f} %<br>'
                    f'OFE ke Gap ≤ 1 %: {fmt_ofe(conv) if pd.notna(conv) else ("tidak berlaku (baseline)" if row.method in ("K-Means", "PAM") else "tidak tercapai")}'
                    '</div>', unsafe_allow_html=True)

# =============================================================================
# BAGIAN 4 — Tab analisis
# =============================================================================
t1, t2, t3, t4 = st.tabs(["Kualitas objective", "Konvergensi", "Metrik validasi", "Uji statistik"])
with t1:
    c1, c2 = st.columns([1.6, 1])
    with card(c1):
        chart(boxplot_figure(rf, title="Sebaran objective antarrepetisi", ylabel=OBJ_LABEL[fam]))
    with card(c2):
        fig = px.bar(summ, x="method", y="hit_rate", color="method", color_discrete_map=PALETTE,
                     text=summ["hit_rate"].map(lambda v: f"{v * 100:.0f} %"))
        fig.update_layout(showlegend=False)
        fig.update_yaxes(title="hit rate (Gap ≤ 0,1 %)", range=[0, 1.05], tickformat=".0%")
        fig.update_xaxes(title=None)
        chart(fig_layout(fig, title="Hit rate"))
with t2:
    with card():
        chart(convergence_figure(rf, curves, band=True, title="Median gap best-so-far terhadap OFE (pita = IQR)"))
        st.markdown('<div class="cl-small">Kurva disimpan per 10 OFE. Baseline tidak memakai budget OFE sehingga tidak '
                    'digambar.</div>', unsafe_allow_html=True)
with t3:
    st.markdown('<div class="cl-small">Metrik validasi bersifat sekunder; ARI dan NMI memakai label hanya sebagai '
                'pengecekan akhir.</div>', unsafe_allow_html=True)
    val = summ[["method", "n_run", "silhouette", "dbi", "chi", "ari", "nmi", "runtime_mean", "ofe_mean"]]
    show_table(val.rename(columns={"method": "metode", "runtime_mean": "runtime (rata-rata)",
                                   "ofe_mean": "ofe (rata-rata)"}), distance=distance, has_label=has_label)
    opts = ["silhouette", "runtime", "ofe"] + (["dbi", "chi"] if distance != "gower" else []) + \
           (["ari", "nmi"] if has_label else [])
    met = st.selectbox("Sebaran per run", opts)
    with card():
        chart(boxplot_figure(rf, y=met, title=met, ylabel=met))
with t4:
    if rf.groupby("method").size().min() < 3:
        st.info("Uji statistik memerlukan minimal 3 repetisi per metode.")
    else:
        kw, dunn = stats.family_tests(rf)
        st.markdown("**Kruskal-Wallis** (baseline vs GA vs SA)")
        show_table(kw.drop(columns=["family"]))
        st.markdown("**Dunn post-hoc**, koreksi Holm")
        show_table(dunn.drop(columns=["family"]))
        # Holm lintas dataset: dihitung atas semua dataset dan keluarga pada sumber terpilih, lalu disaring.
        gvs_all = stats.ga_vs_sa(runs_all[runs_all["context"] == "eksperimen"])
        gvs = gvs_all[(gvs_all["dataset"].astype(str) == ds) & (gvs_all["family"] == fam)]
        st.markdown("**GA vs SA**: Wilcoxon rank-sum dua sisi, Vargha-Delaney A12, uji Fisher untuk hit rate")
        show_table(gvs.drop(columns=["family", "dataset"]).rename(columns={"interpretasi": "interpretasi A12"}))
        st.markdown('<div class="cl-small">A12 > 0,5: GA cenderung menghasilkan objective lebih kecil. p_holm: koreksi Holm '
                    'lintas dataset dan keluarga pada sumber ini.</div>', unsafe_allow_html=True)

# =============================================================================
# BAGIAN 5 — Tabel ringkasan lengkap
# =============================================================================
with st.expander("Tabel ringkasan lengkap"):
    show_table(summ.drop(columns=["family", "dataset"]).rename(columns={"method": "metode"}),
               distance=distance, has_label=has_label)
