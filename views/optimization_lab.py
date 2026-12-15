"""Halaman Optimization Lab — menjalankan metode yang dikonfigurasi dan memantau progresnya.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.5; Rancangan Revisi 5 Bagian 12.4 (definisi OFE),
12.5 (mode interaktif), 12.7 (Mode Demo).

Isi file:
    BAGIAN 1  Setup halaman dan header
    BAGIAN 2  Kontrol run (mode eksekusi, metode, tombol Jalankan)
    BAGIAN 3  Kartu status (Ready/Running/Completed/Failed, progres, OFE, best objective, waktu)
    BAGIAN 4  Eksekusi run dengan callback OFE nyata
    BAGIAN 5  Hasil batch terakhir (konvergensi, boxplot per keluarga, tabel)

State sesi: membaca prep, K, run_config, demo_autorun; menulis log, curves, labels, solutions, last_batch,
lab_status, failed_runs.
"""
import time
from datetime import datetime

import streamlit as st

from clusterlab import config
from ui_common import (FAMILY_LABEL, OBJ_LABEL, SRC_SESSION, badge, boxplot_figure, card, chart, convergence_figure,
                       data_context, header, kpi, link, method_params, page_setup, require_data, run_and_log,
                       section, session_runs, show_table)

# =============================================================================
# BAGIAN 1 — Setup halaman dan header
# =============================================================================
page_setup()
ss = st.session_state
cfg = ss.run_config
header("Analisis Clustering / Optimization Lab", "Optimization Lab",
       "Jalankan metode yang dikonfigurasi dan pantau OFE serta konvergensinya.",
       data_context(K=ss.K, extra=[f"budget {cfg['budget']:,} OFE", f"{cfg['reps']} repetisi",
                                   f"stagnation stop {'aktif' if cfg['stagnation'] else 'mati'}"]))
if not require_data(need_k=True):
    st.stop()
prep, K = ss.prep, ss.K
methods = [m for m in cfg["methods"] if m in prep.scenario.methods]
if not methods:
    st.warning("Tidak ada metode yang valid untuk dataset ini. Pilih metode di Clustering Configuration.")
    link("config")
    st.stop()

# =============================================================================
# BAGIAN 2 — Kontrol run
# Tidak ada tombol Stop: Streamlit tidak dapat menghentikan run secara andal (Brief v3 Bagian 0).
# =============================================================================
autorun = ss.pop("demo_autorun", False)
with card():
    c1, c2, c3 = st.columns([1.3, 2, 1], vertical_alignment="bottom")
    exec_mode = c1.radio("Mode eksekusi", ["Semua metode", "Satu metode"], horizontal=True)
    single = c2.selectbox("Metode", methods, disabled=exec_mode == "Semua metode")
    go_run = c3.button("Jalankan", type="primary", width="stretch")
    st.markdown(f'<div class="cl-small">Metode terpilih: {", ".join(methods)}. Run berakhir saat budget habis, '
                'stagnasi (bila aktif), atau konvergen (baseline).</div>', unsafe_allow_html=True)
if autorun:
    st.info("Mode Demo: menjalankan seluruh metode dengan preset ringan.")
to_run = methods if exec_mode == "Semua metode" else [single]

# =============================================================================
# BAGIAN 3 — Kartu status
# Semua nilai berasal dari callback OFECounter selama run (tidak ada progres buatan).
# =============================================================================
section("Status")
status_box = card()
with status_box:
    s_badge = st.empty()
    bar = st.progress(0.0)
    cols = st.columns(4)
    slot_m, slot_ofe, slot_best, slot_t = (c.empty() for c in cols)


def render_status(status, method="—", rep="—", used=None, budget=None, best=None, elapsed=0.0, done=0, total=0):
    """Gambar ulang kartu status dengan nilai terbaru dari callback."""
    s_badge.markdown(f"Status &nbsp;{badge(status)} &nbsp;<span class='cl-small'>{done} dari {total} run selesai</span>",
                     unsafe_allow_html=True)
    with slot_m.container():
        kpi("Metode · repetisi", f"{method}", f"repetisi {rep}")
    with slot_ofe.container():
        kpi("OFE terpakai", "—" if used is None else f"{used:,}", None if budget is None else f"dari {budget:,}")
    with slot_best.container():
        kpi("Best objective", "—" if best is None else f"{best:,.4f}", None)
    with slot_t.container():
        kpi("Waktu berjalan", f"{elapsed:.1f} s", None)


render_status(ss.lab_status if not (go_run or autorun) else "Ready", total=len(to_run) * cfg["reps"])

# =============================================================================
# BAGIAN 4 — Eksekusi
# Setiap run memanggil clusterlab.experiment.run_method lewat run_and_log. Bila satu run error,
# status menjadi Failed, pesan ditampilkan, dan run yang sudah selesai tetap tersimpan.
# =============================================================================
if go_run or autorun:
    total = len(to_run) * cfg["reps"]
    ids, done, t0 = [], 0, time.time()
    ss.lab_status = "Running"
    failed = None
    for m in to_run:
        for r in range(cfg["reps"]):
            seed = cfg["seed"] + r

            def cb(used, budget, best, m=m, r=r):
                render_status("Running", m, f"{r + 1}/{cfg['reps']}", used, budget, best, time.time() - t0, done, total)

            render_status("Running", m, f"{r + 1}/{cfg['reps']}", 0, cfg["budget"] if m in config.METAHEURISTICS else None,
                          None, time.time() - t0, done, total)
            try:
                res, rec = run_and_log(m, prep, K, seed, method_params(m, cfg), cfg["budget"], "interaktif", callback=cb)
            except Exception as e:  # noqa: BLE001
                failed = (m, seed, str(e))
                ss.failed_runs.append(dict(timestamp=datetime.now().isoformat(timespec="seconds"),
                                           dataset=prep.code or prep.name, method=m, K=K, seed=seed, error=str(e)))
                break
            ids.append(rec["run_id"])
            done += 1
            bar.progress(done / total)
            render_status("Running", m, f"{r + 1}/{cfg['reps']}", rec["ofe"], cfg["budget"] if m in config.METAHEURISTICS else None,
                          rec["objective"], time.time() - t0, done, total)
        if failed:
            break
    ss.last_batch = ids
    ss.lab_status = "Failed" if failed else "Completed"
    # Kartu status akhir menampilkan run terakhir yang selesai (nilai nyata, bukan placeholder).
    last = ss.log[-1] if ids else None
    render_status(ss.lab_status, last["method"] if last else "—",
                  f"{(len(ids) - 1) % cfg['reps'] + 1}/{cfg['reps']}" if last else "—",
                  last["ofe"] if last else None, cfg["budget"] if last and last["method"] in config.METAHEURISTICS else None,
                  last["objective"] if last else None, time.time() - t0, done, total)
    if failed:
        st.error(f"Run {failed[0]} (seed {failed[1]}) gagal: {failed[2]}. {done} run yang sudah selesai tetap tersimpan.")
    else:
        st.success(f"{total} run selesai dalam {time.time() - t0:.1f} detik.")

# =============================================================================
# BAGIAN 5 — Hasil batch terakhir
# Konvergensi = kurva best-so-far terhadap OFE (sekaligus "objective trace"). Boxplot dipisah per
# keluarga karena SSE dan total distance tidak boleh berada pada satu sumbu.
# =============================================================================
if ss.last_batch:
    runs = session_runs()
    batch = runs[runs["run_id"].isin(ss.last_batch)]
    section("Hasil batch terakhir", SRC_SESSION)
    if batch["small_cluster_warning"].any():
        st.warning("Ada run dengan cluster sangat kecil (< 2 % observasi). Periksa di Cluster Visualization.")
    with card():
        chart(convergence_figure(batch, ss.curves, title="Konvergensi: median gap best-so-far terhadap OFE"))
        st.markdown('<div class="cl-small">Gap dihitung terhadap J* tiap keluarga di dalam batch ini. Baseline tidak '
                    'memakai budget OFE sehingga tidak digambar.</div>', unsafe_allow_html=True)
    fams = [f for f in ("kmeans", "kmedoids") if (batch["family"] == f).any()]
    cols = st.columns(len(fams))
    for col, fam in zip(cols, fams):
        with card(col):
            sub = batch[batch["family"] == fam]
            chart(boxplot_figure(sub, title=FAMILY_LABEL[fam], ylabel=OBJ_LABEL[fam]))
    with st.expander("Tabel hasil batch"):
        show = batch[["method", "seed", "objective", "gap", "ofe", "iterations", "runtime", "stop_reason",
                      "silhouette", "dbi", "chi", "ari", "nmi", "min_cluster_size"]]
        show_table(show.rename(columns={"method": "metode", "stop_reason": "alasan berhenti"}),
                   distance=prep.distance, has_label=prep.y is not None)
    c1, c2 = st.columns(2)
    with c1:
        link("viz", "Lihat partisi di Cluster Visualization")
    with c2:
        link("compare", "Bandingkan metode di Method Comparison")
