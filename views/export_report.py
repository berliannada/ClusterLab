"""Halaman Export & Report — mengunduh hasil dalam format yang sudah dihasilkan aplikasi.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.10; Rancangan Revisi 5 Bagian 12.3 (konfigurasi)
dan 7.4 (tabel statistik).

Isi file:
    BAGIAN 1  Setup halaman
    BAGIAN 2  Fungsi pembentuk file (Excel, ringkasan Markdown)
    BAGIAN 3  Kartu ekspor hasil sesi ini
    BAGIAN 4  Kartu ekspor hasil eksperimen offline

State sesi: membaca log, curves, run_config, prep, K. Tidak menulis state.
"""
import io
import json
from datetime import datetime

import pandas as pd
import streamlit as st

from clusterlab import stats
from ui_common import card, convergence_figure, header, load_offline, page_setup, section, session_runs

# =============================================================================
# BAGIAN 1 — Setup halaman
# =============================================================================
page_setup()
ss = st.session_state
header("Hasil & Bantuan / Export & Report", "Export & Report",
       "Unduh hasil run, tabel statistik, grafik, dan konfigurasi untuk laporan.")


# =============================================================================
# BAGIAN 2 — Fungsi pembentuk file
# Isi file identik dengan versi sebelum redesign; hanya tampilannya yang berubah.
# =============================================================================
def _as_experiment(runs: pd.DataFrame) -> pd.DataFrame:
    """Run interaktif diperlakukan sebagai satu kelompok agar fungsi clusterlab.stats dapat dipakai."""
    return runs.assign(context=runs["context"].replace({"interaktif": "eksperimen"}))


def excel_bytes(runs: pd.DataFrame) -> bytes:
    """Excel berisi ringkasan, Kruskal-Wallis, Dunn-Holm, GA vs SA (bila repetisi >= 3), dan semua run."""
    buf = io.BytesIO()
    r = _as_experiment(runs)
    with pd.ExcelWriter(buf) as xw:
        stats.summary_table(r).to_excel(xw, sheet_name="ringkasan", index=False)
        if r.groupby(["dataset", "method"]).size().min() >= 3:
            kw, dunn = stats.family_tests(r)
            kw.to_excel(xw, sheet_name="kruskal", index=False)
            dunn.to_excel(xw, sheet_name="dunn_holm", index=False)
            stats.ga_vs_sa(r).to_excel(xw, sheet_name="ga_vs_sa", index=False)
        runs.to_excel(xw, sheet_name="semua_run", index=False)
    return buf.getvalue()


def report_md(runs: pd.DataFrame, title: str) -> str:
    """Ringkasan Markdown per dataset dan metode (mean, SD, gap, hit rate, Silhouette, runtime)."""
    s = stats.summary_table(_as_experiment(runs))
    lines = [f"# {title}", f"_Dibuat {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for ds, g in s.groupby("dataset"):
        K = int(runs.loc[runs["dataset"] == ds, "K"].iloc[0])
        lines += [f"## Dataset {ds} (K = {K})", "",
                  "| Metode | n run | Mean objective | SD | Gap rata-rata (%) | Hit rate | Silhouette | Runtime (s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for x in g.itertuples():
            lines.append(f"| {x.method} | {x.n_run} | {x.obj_mean:.4f} | {x.obj_sd:.4f} | {x.gap_mean:.4f} | "
                         f"{x.hit_rate:.2f} | {x.silhouette:.3f} | {x.runtime_mean:.3f} |")
        lines.append("")
    return "\n".join(lines)


def export_card(col, title: str, fmt: str, desc: str, payload, fname: str, mime: str, reason: str = "belum ada run"):
    """Kartu ekspor: nama, format, isi file, dan tombol unduh (nonaktif dengan alasan bila payload None)."""
    with card(col):
        st.markdown(f"**{title}** &nbsp;<span class='cl-small'>{fmt}</span>", unsafe_allow_html=True)
        st.markdown(f'<div class="cl-small" style="min-height:40px">{desc}</div>', unsafe_allow_html=True)
        if payload is None:
            st.button("Unduh", disabled=True, key=f"dis_{fname}", help=f"Tidak tersedia: {reason}.")
            st.markdown(f'<div class="cl-small">Tidak tersedia: {reason}.</div>', unsafe_allow_html=True)
        else:
            st.download_button("Unduh", payload, fname, mime, key=f"dl_{fname}")


# =============================================================================
# BAGIAN 3 — Hasil sesi ini
# =============================================================================
sr = session_runs()
has = not sr.empty
section("Hasil sesi ini", "Run interaktif dari Optimization Lab (dapat memakai stagnation stop).")
c1, c2, c3 = st.columns(3)
export_card(c1, "Semua run", "CSV", "Satu baris per run: konfigurasi, objective, gap, OFE, runtime, metrik, alasan berhenti.",
            sr.to_csv(index=False) if has else None, "clusterlab_sesi_runs.csv", "text/csv")
export_card(c2, "Ringkasan dan uji statistik", "Excel",
            "Sheet ringkasan, Kruskal-Wallis, Dunn-Holm, GA vs SA (bila repetisi ≥ 3), dan semua run.",
            excel_bytes(sr) if has else None, "clusterlab_sesi.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
export_card(c3, "Ringkasan laporan", "Markdown", "Tabel ringkas per dataset dan metode, siap disalin ke laporan.",
            report_md(sr, "Ringkasan Hasil ClusterLab (sesi)") if has else None, "clusterlab_ringkasan.md", "text/markdown")
c1, c2, _ = st.columns(3)
export_card(c1, "Grafik konvergensi", "HTML interaktif", "Median gap best-so-far terhadap OFE per metode metaheuristik.",
            convergence_figure(sr, ss.curves, title="Konvergensi").to_html(include_plotlyjs="cdn") if has else None,
            "konvergensi.html", "text/html")
cfg = dict(ss.run_config)
if ss.prep is not None:
    cfg.update(dataset=ss.prep.name, K=ss.K, scenario=ss.prep.scenario.code, distance=ss.prep.distance,
               preprocessing=ss.prep.notes, features=list(map(str, ss.prep.features)))
export_card(c2, "Konfigurasi", "JSON", "Metode, budget, seed, repetisi, parameter GA/SA, dataset, K, dan catatan preprocessing.",
            json.dumps(cfg, indent=2, default=str), "clusterlab_config.json", "application/json")

# =============================================================================
# BAGIAN 4 — Hasil eksperimen offline
# =============================================================================
off, _ = load_offline("main")
sens, _ = load_offline("sensitivity")
section("Hasil eksperimen offline", "Dari results/: 30 repetisi, tepat 5.000 OFE, tanpa stagnasi (hasil untuk laporan).")
reason = "jalankan experiment_runner.py atau notebook eksperimen"
c1, c2, c3 = st.columns(3)
export_card(c1, "Eksperimen utama", "Excel", "Ringkasan, Kruskal-Wallis, Dunn-Holm, GA vs SA, dan semua run eksperimen utama.",
            excel_bytes(off) if off is not None else None, "clusterlab_eksperimen_utama.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", reason)
export_card(c2, "Ringkasan Bab IV", "Markdown", "Tabel ringkas hasil eksperimen utama per dataset dan metode.",
            report_md(off, "Hasil Eksperimen Utama ClusterLab") if off is not None else None,
            "clusterlab_bab4_ringkasan.md", "text/markdown", reason)
export_card(c3, "Sensitivity", "CSV", "Ringkasan per metode, faktor, dan level, beserta p-value Kruskal-Wallis.",
            stats.sensitivity_summary(sens).to_csv(index=False) if sens is not None else None,
            "clusterlab_sensitivity.csv", "text/csv", reason)
