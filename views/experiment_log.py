"""Halaman Experiment Log — menelusuri setiap run beserta konfigurasinya untuk reproducibility.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.9 (termasuk dua aksi tambahan yang diizinkan
di Bagian 0); Rancangan Revisi 5 Bagian 12.3 (isi Experiment Log).

Isi file:
    BAGIAN 1  Setup halaman dan penggabungan sumber log
    BAGIAN 2  Filter
    BAGIAN 3  Tabel log
    BAGIAN 4  Detail run dan aksi (lihat detail, buka di visualisasi, pakai konfigurasi lagi)
    BAGIAN 5  Unduh dan kosongkan log

State sesi: membaca log, curves, labels, failed_runs, prep, run_config; menulis viz_run, run_config,
serta mengosongkan log/curves/labels/solutions/last_batch/failed_runs saat diminta.
"""
import json

import pandas as pd
import streamlit as st

from clusterlab import config
from ui_common import (card, empty_state, header, load_offline, page_path, page_setup, params_text, run_status,
                       section, session_runs, show_table)

# =============================================================================
# BAGIAN 1 — Setup halaman dan penggabungan sumber log
# Run offline hanya dapat dilihat detailnya (label dan solusi tidak tersimpan di results/).
# =============================================================================
page_setup()
ss = st.session_state
header("Hasil & Bantuan / Experiment Log", "Experiment Log",
       "Telusuri setiap run beserta konfigurasi dan alasan berhentinya.")

frames = []
sr = session_runs()
if not sr.empty:
    frames.append(sr.assign(sumber="sesi"))
if ss.failed_runs:
    frames.append(pd.DataFrame(ss.failed_runs).assign(sumber="sesi", status="Failed", run_id=lambda d: [
        f"gagal-{i + 1}" for i in range(len(d))], context="interaktif"))
inc_off = st.toggle("Sertakan run eksperimen offline (results/)", value=False)
if inc_off:
    for pre in ("main", "sensitivity"):
        r, _ = load_offline(pre)
        if r is not None:
            frames.append(r.assign(sumber=f"offline: {pre}"))
if not frames:
    empty_state("Log masih kosong. Jalankan metode di Optimization Lab.", "lab", "Buka Optimization Lab")
    st.stop()
log = pd.concat(frames, ignore_index=True)
if "status" not in log:
    log["status"] = None
log["status"] = log["status"].where(log["status"].notna(), log["stop_reason"].map(run_status))

# =============================================================================
# BAGIAN 2 — Filter
# =============================================================================
c1, c2, c3, c4 = st.columns(4)
dsel = c1.multiselect("Dataset", placeholder="Semua", options=sorted(log["dataset"].astype(str).unique()))
msel = c2.multiselect("Metode", placeholder="Semua", options=sorted(log["method"].astype(str).unique()))
ssel = c3.multiselect("Status", placeholder="Semua", options=sorted(log["status"].astype(str).unique()))
srcsel = c4.multiselect("Sumber", placeholder="Semua", options=sorted(log["sumber"].unique()))
f = log
if dsel: f = f[f["dataset"].astype(str).isin(dsel)]
if msel: f = f[f["method"].astype(str).isin(msel)]
if ssel: f = f[f["status"].astype(str).isin(ssel)]
if srcsel: f = f[f["sumber"].isin(srcsel)]

# =============================================================================
# BAGIAN 3 — Tabel log
# =============================================================================
cols = ["run_id", "timestamp", "sumber", "dataset", "method", "K", "seed", "status", "objective", "ofe", "runtime"]
view = f[[c for c in cols if c in f]].rename(columns={"timestamp": "waktu", "method": "metode"})
show_table(view, height=min(420, 38 + 35 * len(view)))
st.markdown(f'<div class="cl-small">{len(f)} dari {len(log)} run ditampilkan.</div>', unsafe_allow_html=True)

# =============================================================================
# BAGIAN 4 — Detail run dan aksi
# "Buka di Cluster Visualization" dan "Pakai konfigurasi ini lagi" hanya untuk run sesi yang sukses,
# karena keduanya memerlukan label/solusi atau parameter yang tersimpan di sesi.
# =============================================================================
section("Detail run")
if f.empty:
    st.stop()
sel = st.selectbox("Pilih run", f["run_id"].tolist())
row = f.set_index("run_id").loc[sel]
if isinstance(row, pd.DataFrame):
    row = row.iloc[0]
is_session_ok = row["sumber"] == "sesi" and sel in ss.labels
with card():
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown("**Catatan run**")
        detail = {k: (v if isinstance(v, (int, float, bool)) and not pd.isna(v) else str(v))
                  for k, v in row.drop(labels=[c for c in ("params",) if c in row]).items() if str(v) != "nan"}
        st.json(detail, expanded=True)
    with c2:
        st.markdown("**Parameter algoritma**")
        st.code(params_text(row.get("params", "{}")), language="json")
        if row["sumber"] == "sesi" and ss.prep is not None and ss.prep.notes:
            st.markdown("**Catatan preprocessing dataset aktif**")
            for n in ss.prep.notes:
                st.markdown(f"- {n}")
    a1, a2, _ = st.columns([1.3, 1.3, 2])
    if a1.button("Buka di Cluster Visualization", disabled=not is_session_ok,
                 help=None if is_session_ok else "Hanya untuk run sesi ini yang selesai."):
        ss.viz_run = sel
        st.switch_page(page_path("viz"))
    if a2.button("Pakai konfigurasi ini lagi", disabled=not is_session_ok,
                 help="Salin metode, seed, budget, dan parameter run ini ke Clustering Configuration."):
        p = json.loads(row.get("params") or "{}")
        cfg = dict(ss.run_config)
        m = str(row["method"])
        cfg["methods"] = [m]
        cfg["seed"] = int(row["seed"])
        cfg["reps"] = 1
        if not pd.isna(row.get("budget")):
            cfg["budget"] = int(row["budget"])
        if m.startswith("GA"):
            cfg["ga"] = {**config.GA_DEFAULTS, **{k: v for k, v in p.items() if k in config.GA_DEFAULTS}}
        if m.startswith("SA"):
            cfg["sa"] = {**config.SA_DEFAULTS, **{k: v for k, v in p.items() if k in config.SA_DEFAULTS}}
        cfg["stagnation"] = bool(p.get("stagnation"))
        cfg["mode"] = "Advanced" if p else cfg["mode"]
        ss.run_config = cfg
        for mm in config.ALL_METHODS:
            ss.pop(f"chk_{mm}", None)       # agar checkbox di Configuration membaca konfigurasi baru
        st.switch_page(page_path("config"))

# =============================================================================
# BAGIAN 5 — Unduh dan kosongkan log
# =============================================================================
c1, c2, _ = st.columns([1, 1, 3])
c1.download_button("Unduh log (CSV)", f.to_csv(index=False), "clusterlab_experiment_log.csv", "text/csv")
with c2.popover("Kosongkan log sesi"):
    st.markdown("Semua run sesi ini akan dihapus. Hasil offline tidak terpengaruh.")
    if st.button("Ya, kosongkan", type="primary"):
        ss.log, ss.curves, ss.labels, ss.solutions, ss.last_batch, ss.failed_runs = [], {}, {}, {}, [], []
        ss.viz_run = None
        st.rerun()
