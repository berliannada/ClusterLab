"""Halaman Cluster Visualization — menelaah partisi yang dihasilkan satu run.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.6; Rancangan Revisi 5 Bagian 7.3 (metrik)
dan 3.6 (label hanya untuk pengecekan akhir).

Isi file:
    BAGIAN 1  Setup halaman, header, dan pemilihan run
    BAGIAN 2  Angka kunci run terpilih
    BAGIAN 3  Proyeksi 2D (PCA untuk numerik, MDS klasik untuk Gower) dan ukuran cluster
    BAGIAN 4  Profil cluster
    BAGIAN 5  Pengecekan akhir terhadap label (ARI, NMI, crosstab)

State sesi: membaca prep, K, log, labels, solutions, viz_run (dari Experiment Log); menulis viz_run.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_common import (CLUSTER_COLORS, OBJ_LABEL, SRC_SESSION, card, chart, cluster_color_map, data_context,
                       embed_2d, empty_state, fig_layout, header, kpi_row, page_setup, require_data, section,
                       session_runs)

# =============================================================================
# BAGIAN 1 — Setup halaman, header, dan pemilihan run
# Hanya run sesi ini yang punya label dan solusi tersimpan; hasil offline tidak dapat divisualisasikan.
# =============================================================================
page_setup()
ss = st.session_state
header("Analisis Clustering / Cluster Visualization", "Cluster Visualization",
       "Telaah partisi satu run: sebaran cluster, ukuran, dan profilnya.",
       data_context(K=ss.K, source=SRC_SESSION))
if not require_data(need_k=True):
    st.stop()
prep = ss.prep
runs = session_runs()
if not runs.empty:
    runs = runs[(runs["dataset"] == (prep.code or prep.name)) & (runs["n"] == prep.n)]
if runs.empty:
    empty_state("Belum ada run untuk dataset ini. Jalankan metode di Optimization Lab.", "lab", "Buka Optimization Lab")
    st.stop()

runs = runs.sort_values(["family", "method", "objective"])
opts = {r.run_id: f"{r.method} · seed {r.seed} · objective {r.objective:.4f} · K = {r.K}" for r in runs.itertuples()}
ids = list(opts)
pre = ss.get("viz_run")
rid = st.selectbox("Run", ids, index=ids.index(pre) if pre in ids else 0, format_func=opts.get)
ss.viz_run = rid
rec = runs.set_index("run_id").loc[rid]
lab = np.asarray(ss.labels[rid])
sol = ss.solutions.get(rid)

# =============================================================================
# BAGIAN 2 — Angka kunci run terpilih
# =============================================================================
kpi_row([("Objective", f"{rec.objective:,.4f}", OBJ_LABEL[rec.family]),
         ("Silhouette", f"{rec.silhouette:.3f}" if pd.notna(rec.silhouette) else "—", "lebih besar lebih baik"),
         ("OFE", f"{int(rec.ofe):,}", None), ("Alasan berhenti", rec.stop_reason, None)])

# =============================================================================
# BAGIAN 3 — Proyeksi 2D dan ukuran cluster
# Data numerik memakai PCA; data campuran memakai MDS klasik dari matriks Gower karena PCA tidak
# berlaku untuk variabel kategorik. Warna cluster tetap sama untuk ID yang sama (ui_common).
# =============================================================================
section("Sebaran cluster")
cmap = cluster_color_map(lab)
order = sorted(cmap, key=int)
focus = st.segmented_control("Sorot cluster", ["Semua"] + order, default="Semua",
                             help="Menyorot satu cluster pada grafik dan profil.")
Z, evr, how = embed_2d(prep)
dfp = pd.DataFrame({"dim1": Z[:, 0], "dim2": Z[:, 1], "cluster": lab.astype(str), "observasi": np.arange(len(lab))})
c1, c2 = st.columns([2, 1])
with card(c1):
    fig = px.scatter(dfp, x="dim1", y="dim2", color="cluster", color_discrete_map=cmap,
                     category_orders={"cluster": order}, hover_data={"observasi": True, "dim1": ":.3f", "dim2": ":.3f"})
    fig.update_traces(marker=dict(size=7, line=dict(width=0)))
    if focus and focus != "Semua":
        for tr in fig.data:
            tr.marker.opacity = 0.9 if tr.name == focus else 0.12
    if rec.family == "kmedoids" and sol is not None:
        fig.add_trace(go.Scatter(x=Z[sol, 0], y=Z[sol, 1], mode="markers", name="medoid",
                                 marker=dict(symbol="x", size=13, color="#142D4E", line=dict(width=2))))
    elif rec.family == "kmeans" and sol is not None and prep.X is not None:
        from sklearn.decomposition import PCA
        Cz = PCA(2).fit(prep.X).transform(sol)
        fig.add_trace(go.Scatter(x=Cz[:, 0], y=Cz[:, 1], mode="markers", name="centroid",
                                 marker=dict(symbol="x", size=13, color="#142D4E", line=dict(width=2))))
    ax = ("PC" if how == "PCA" else "MDS ")
    fig.update_xaxes(title=f"{ax}1" + (f" ({evr[0] * 100:.1f} %)" if evr is not None else ""))
    fig.update_yaxes(title=f"{ax}2" + (f" ({evr[1] * 100:.1f} %)" if evr is not None else ""))
    title = how + (f" · varians terjelaskan {evr.sum() * 100:.1f} %" if evr is not None else "")
    chart(fig_layout(fig, h=430, title=title))
    st.markdown('<div class="cl-small">Proyeksi 2D hanya untuk visualisasi; clustering dilakukan pada seluruh fitur.</div>',
                unsafe_allow_html=True)
with card(c2):
    sizes = pd.Series(lab).value_counts().sort_index()
    fs = go.Figure(go.Bar(x=[str(i) for i in sizes.index], y=sizes.values,
                          marker_color=[CLUSTER_COLORS[int(i) % len(CLUSTER_COLORS)] for i in sizes.index],
                          hovertemplate="cluster %{x}<br>%{y} observasi<extra></extra>"))
    fs.update_xaxes(title="cluster", type="category")
    fs.update_yaxes(title="jumlah observasi")
    chart(fig_layout(fs, h=430, title="Ukuran cluster"))

# =============================================================================
# BAGIAN 4 — Profil cluster
# Nilai sebelum standardisasi: rata-rata untuk variabel numerik, modus untuk variabel kategorik.
# =============================================================================
section("Profil cluster", "Rata-rata (numerik) dan modus (kategorik) pada skala asli, sebelum standardisasi.")
F = prep.frame.copy()
F["cluster"] = lab
num = [c for c in prep.features if prep.eff_types.get(c) == "kontinu"]
cat = [c for c in prep.features if c not in num]
prof = F.groupby("cluster")[num].mean() if num else pd.DataFrame(index=sorted(set(lab)))
for c in cat:
    prof[c] = F.groupby("cluster")[c].agg(lambda s: s.mode().iloc[0])
prof.insert(0, "n", F.groupby("cluster").size())
if focus and focus != "Semua":
    prof = prof.loc[[int(focus)]]
st.dataframe(prof.round(3), width="stretch")

# =============================================================================
# BAGIAN 5 — Pengecekan akhir terhadap label
# Label tidak dipakai dalam analisis (memilih K maupun clustering); hanya untuk kesesuaian akhir.
# =============================================================================
if prep.y is not None:
    with st.expander("Pengecekan akhir terhadap label (ARI, NMI)"):
        st.markdown('<div class="cl-small">Label tidak dipakai dalam analisis; tabel ini hanya menunjukkan kesesuaian '
                    'struktur cluster dengan label referensi.</div>', unsafe_allow_html=True)
        st.markdown(f"ARI = **{rec.ari:.3f}** · NMI = **{rec.nmi:.3f}**")
        st.dataframe(pd.crosstab(pd.Series(lab, name="cluster"), pd.Series(prep.y, name="label")), width="stretch")
