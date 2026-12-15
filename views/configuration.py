"""Halaman Clustering Configuration — memilih metode dan parameter untuk run berikutnya.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.4; Rancangan Revisi 5 Bagian 5.1 (Default GA),
5.2 (Default SA, persamaan 5.6-5.7), 5.5 (Adaptive Step), 5.12 (radius rho), 12.5 (stagnasi interaktif).

Isi file:
    BAGIAN 1  Setup halaman dan header
    BAGIAN 2  Pemilihan metode (kartu 2 x 3 per keluarga)
    BAGIAN 3  Pengaturan run (budget, seed, repetisi, stagnasi)
    BAGIAN 4  Parameter lanjutan GA/SA (hanya untuk metode terpilih)
    BAGIAN 5  Estimasi beban, reset, dan simpan

State sesi: membaca prep, K, run_config; menulis run_config.
"""
import streamlit as st

from clusterlab import config
from ui_common import (METHOD_DESC, METHOD_LONG, badge, card, data_context, default_run_config, header, link,
                       page_setup, require_data, section)

# =============================================================================
# BAGIAN 1 — Setup halaman dan header
# =============================================================================
page_setup()
ss = st.session_state
header("Analisis Clustering / Clustering Configuration", "Clustering Configuration",
       "Pilih metode yang dijalankan dan atur budget serta parameter GA/SA.",
       data_context(K=ss.K))
if not require_data(need_k=True):
    st.stop()
prep, cfg = ss.prep, ss.run_config

# =============================================================================
# BAGIAN 2 — Pemilihan metode
# Baris 1 keluarga K-Means, baris 2 keluarga K-Medoids. Metode yang tidak tersedia diredupkan:
# pada skenario S2/S3 rata-rata tidak bermakna untuk variabel kategorik, jadi hanya keluarga
# K-Medoids dengan jarak Gower yang valid (Tabel 3.1).
# =============================================================================
section("Metode", "Perbandingan dilakukan di dalam keluarga yang sama: SSE untuk K-Means, total distance untuk K-Medoids.")
avail = set(prep.scenario.methods)
# Bila konfigurasi tersimpan tidak memuat metode yang valid untuk dataset ini (mis. pindah ke data campuran),
# semua metode yang tersedia dipilih sebagai awal.
preselect = [m for m in cfg["methods"] if m in avail] or list(avail)
methods = []
for fam_methods in (config.KMEANS_FAMILY, config.KMEDOIDS_FAMILY):
    cols = st.columns(3)
    for col, m in zip(cols, fam_methods):
        ok = m in avail
        with col.container(border=True, key=f"mcard-{'on' if ok else 'off'}-{m}"):
            val = st.checkbox(METHOD_LONG[m], value=ok and m in preselect, disabled=not ok, key=f"chk_{m}")
            st.markdown(f'<div class="cl-small" style="min-height:34px">{METHOD_DESC[m]}</div>', unsafe_allow_html=True)
            if not ok:
                st.markdown('<div class="cl-small"><b>Tidak tersedia:</b> data campuran memakai jarak Gower, '
                            'hanya keluarga K-Medoids yang valid.</div>', unsafe_allow_html=True)
        if val and ok:
            methods.append(m)
if not methods:
    st.warning("Pilih minimal satu metode.")

# =============================================================================
# BAGIAN 3 — Pengaturan run
# =============================================================================
section("Pengaturan run")
with card():
    c1, c2, c3, c4 = st.columns(4)
    budget = c1.number_input("Budget OFE per run GA/SA", 500, 20000, int(cfg["budget"]), step=500,
                             help=f"Default {config.BUDGET_OFE:,}. Rentang 500-20.000.")
    seed = c2.number_input("Seed awal", 0, 10 ** 6, int(cfg["seed"]),
                           help="Repetisi ke-r memakai seed awal + r - 1.")
    reps = c3.number_input("Repetisi per metode", 1, 30, int(cfg["reps"]), help="Rentang 1-30. Uji statistik memerlukan ≥ 3.")
    stag = c4.toggle("Stagnation stop", value=cfg["stagnation"],
                     help=f"Hanya mode interaktif (12.5): GA {config.INTERACTIVE_STAGNATION['ga']} generasi, "
                          f"SA {config.INTERACTIVE_STAGNATION['sa']:,} iterasi tanpa perbaikan.")
    st.markdown('<div class="cl-small">Hasil untuk laporan dijalankan offline lewat experiment_runner.py '
                '(30 repetisi, tepat 5.000 OFE, tanpa stagnasi).</div>', unsafe_allow_html=True)

# =============================================================================
# BAGIAN 4 — Parameter lanjutan
# Hanya parameter untuk metode terpilih yang ditampilkan; nilai awal = default rancangan.
# =============================================================================
ga, sa = dict(cfg["ga"]), dict(cfg["sa"])
sel_ga = [m for m in methods if m.startswith("GA")]
sel_sa = [m for m in methods if m.startswith("SA")]
mode = "Advanced" if cfg["mode"] == "Advanced" else "Basic"
with st.expander("Parameter lanjutan (opsional)", expanded=mode == "Advanced"):
    if not sel_ga and not sel_sa:
        st.markdown('<div class="cl-small">Tidak ada metode GA/SA yang dipilih; baseline tidak memiliki parameter.</div>',
                    unsafe_allow_html=True)
    use_adv = st.toggle("Ubah parameter dari nilai default", value=mode == "Advanced",
                        help="Bila mati, semua parameter memakai tabel Default GA/SA rancangan.")
    mode = "Advanced" if use_adv else "Basic"
    gcol, scol = st.columns(2, gap="large")
    if sel_ga:
        with gcol:
            st.markdown("**Genetic Algorithm**")
            d = config.GA_DEFAULTS
            ga["pop_size"] = st.select_slider("Population size N", [20, 30, 50, 75, 100], ga["pop_size"],
                                              disabled=not use_adv, help=f"Default {d['pop_size']}.")
            ga["p_crossover"] = st.slider("Crossover probability p_c", 0.0, 1.0, float(ga["p_crossover"]), 0.05,
                                          disabled=not use_adv, help=f"Default {d['p_crossover']}. Rentang 0-1.")
            ga["p_mutation"] = st.slider("Mutation probability p_m", 0.0, 0.5, float(ga["p_mutation"]), 0.01,
                                         disabled=not use_adv,
                                         help=f"Default {d['p_mutation']}. Per koordinat (K-Means), per individu (K-Medoids).")
            if "GA-K-Means" in sel_ga:
                ga["sigma"] = st.slider("Mutation strength σ (GA-K-Means)", 0.01, 0.5, float(ga["sigma"]), 0.01,
                                        disabled=not use_adv, help=f"Default {d['sigma']}; skala data terstandardisasi.")
            if "GA-K-Medoids" in sel_ga:
                ga["rho"] = st.slider("Radius tetangga ρ (GA-K-Medoids)", 0.01, 1.0, float(ga["rho"]), 0.01,
                                      disabled=not use_adv, help=f"Default {d['rho']}. Proporsi non-medoid terdekat (5.12).")
            ga["tournament_size"] = st.slider("Tournament size", 2, 7, int(ga["tournament_size"]), disabled=not use_adv,
                                              help=f"Default {d['tournament_size']}.")
    if sel_sa:
        with scol:
            st.markdown("**Simulated Annealing**")
            d = config.SA_DEFAULTS
            sa["chi0"] = st.slider("Initial acceptance χ₀", 0.3, 0.99, float(sa["chi0"]), 0.01, disabled=not use_adv,
                                   help=f"Default {d['chi0']}. Dipakai untuk kalibrasi T₀ (5.4).")
            sa["L_T"] = st.select_slider("Iterations per temperature L_T", [10, 25, 50, 100, 200], sa["L_T"],
                                         disabled=not use_adv, help=f"Default {d['L_T']}.")
            if "SA-K-Means" in sel_sa:
                sa["step_multiplier"] = st.select_slider("Adaptive step multiplier m (SA-K-Means)",
                                                         [0.25, 0.5, 1.0, 2.0, 4.0], sa["step_multiplier"],
                                                         disabled=not use_adv, help=f"Default {d['step_multiplier']} (5.5).")
            if "SA-K-Medoids" in sel_sa:
                sa["rho"] = st.slider("Radius tetangga ρ (SA-K-Medoids)", 0.01, 1.0, float(sa["rho"]), 0.01,
                                      disabled=not use_adv, help=f"Default {d['rho']} (5.12).")
            # Jadwal turunan budget, hanya ditampilkan (persamaan 5.6-5.7); T0 dikalibrasi saat run.
            b_init = sa["pool_informed"] + sa["pool_random"] + sa["n_calibration"]
            L = max(1, (budget - b_init) // sa["L_T"])
            alpha = (sa["tmin_ratio"]) ** (1 / (L - 1)) if L > 1 else 1.0
            st.markdown(f'<div class="cl-small">Jadwal turunan budget: L = {L} level suhu, α = {alpha:.4f}, '
                        'T_min = 10⁻³·T₀. T₀ dikalibrasi dari data saat run.</div>', unsafe_allow_html=True)
    if not use_adv:
        ga, sa = dict(config.GA_DEFAULTS), dict(config.SA_DEFAULTS)

# =============================================================================
# BAGIAN 5 — Estimasi beban, reset, dan simpan
# Beban kasar = run metaheuristik × budget × n × K; ambang dipilih agar mode interaktif tetap responsif.
# =============================================================================
n_runs = len(methods) * reps
n_meta = sum(1 for m in methods if m in config.METAHEURISTICS) * reps
load = n_meta * budget * prep.n * max(ss.K, 2)
status = "NORMAL" if load <= 3e8 else "WARNING" if load <= 1.5e9 else "BLOCKED"
st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
with card():
    c1, c2, c3 = st.columns([3, 1, 1.2], vertical_alignment="center")
    c1.markdown(f"Estimasi beban: <b>{n_runs} run</b> ({n_meta} metaheuristik × {budget:,} OFE) &nbsp;{badge(status)}",
                unsafe_allow_html=True)
    if c2.button("Reset ke default", width="stretch"):
        ss.run_config = default_run_config()
        for m in config.ALL_METHODS:
            ss.pop(f"chk_{m}", None)
        st.rerun()
    save = c3.button("Simpan konfigurasi", type="primary", width="stretch", disabled=not methods or status == "BLOCKED")
    if status == "BLOCKED":
        st.error("Beban terlalu besar untuk mode interaktif. Kurangi repetisi atau budget, atau jalankan experiment_runner.py.")
if save:
    ss.run_config = dict(methods=methods, mode=mode, budget=int(budget), seed=int(seed), reps=int(reps),
                         stagnation=bool(stag), ga=ga, sa=sa)
    st.success("Konfigurasi disimpan.")
    link("lab", "Lanjut ke Optimization Lab")
