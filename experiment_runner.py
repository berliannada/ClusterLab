"""experiment_runner.py: menjalankan eksperimen offline ClusterLab (Bab 6-8, 12.5).

Contoh:
    python experiment_runner.py --stage kselect            # tahap 1: tetapkan K* (6.3) dan kunci
    python experiment_runner.py --stage main --jobs 4      # tahap 2: 810 run eksperimen utama
    python experiment_runner.py --stage sensitivity        # tahap 3: 420 run OFAT pada Breast Cancer
    python experiment_runner.py --stage all --jobs 4

Stagnation stop selalu mati di sini (stagnation=False dikunci): setiap run GA/SA memakai tepat 5.000 OFE.
Hasil disimpan di folder results/ dan dibaca otomatis oleh aplikasi Streamlit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd

from clusterlab import config, data, experiment, kselect, stats

RES = experiment.RESULTS_DIR
K_FILE = os.path.join(RES, "k_star.json")


def stage_kselect(codes):
    os.makedirs(RES, exist_ok=True)
    rows, kstar = [], {}
    for code in codes:
        d = data.prepare_dataset(code)
        tab, cons = kselect.select_k(d)
        tab.insert(0, "dataset", code)
        rows.append(tab)
        kstar[code] = cons["K_star"]
        print(f"[K] {code}: K* = {cons['K_star']}  kandidat={cons['candidates']}  aturan={cons['rule']}")
    pd.concat(rows).to_csv(os.path.join(RES, "k_selection.csv"), index=False)
    with open(K_FILE, "w") as f:
        json.dump(kstar, f, indent=2)
    print(f"K* dikunci di {K_FILE}. Isikan nilainya ke Tabel 3.6 sebelum eksperimen utama.")
    return kstar


def load_kstar():
    if not os.path.exists(K_FILE):
        sys.exit("K* belum ditetapkan. Jalankan dulu: python experiment_runner.py --stage kselect")
    with open(K_FILE) as f:
        return json.load(f)


def _progress(i, n):
    if i % 25 == 0 or i == n:
        print(f"  {i}/{n} run selesai", flush=True)


def stage_main(codes, reps, jobs, budget):
    kstar = load_kstar()
    ds = {c: data.prepare_dataset(c) for c in codes}
    n_runs = sum(len(d.scenario.methods) for d in ds.values()) * reps
    print(f"[MAIN] {n_runs} run (+ referensi), budget {budget} OFE, stagnasi mati")
    t = time.time()
    runs, curves, labels = experiment.run_main_experiment(ds, {c: kstar[c] for c in codes}, reps=reps,
                                                          budget=budget, n_jobs=jobs, progress=_progress)
    experiment.save_results(runs, curves, "main")
    _write_tables(runs)
    print(f"[MAIN] selesai dalam {time.time() - t:.1f} detik -> results/main_runs.csv")


def stage_sensitivity(code, reps, jobs, budget):
    kstar = load_kstar()
    d = data.prepare_dataset(code)
    print(f"[SENS] OFAT pada {code} dengan K* = {kstar[code]}")
    t = time.time()
    runs, curves = experiment.run_sensitivity(d, kstar[code], reps=reps, budget=budget, n_jobs=jobs,
                                              progress=_progress)
    experiment.save_results(runs, curves, "sensitivity")
    tdir = os.path.join(RES, "tables"); os.makedirs(tdir, exist_ok=True)
    stats.sensitivity_summary(runs).to_csv(os.path.join(tdir, "sensitivity_summary.csv"), index=False)
    print(f"[SENS] selesai dalam {time.time() - t:.1f} detik -> results/sensitivity_runs.csv")


def _write_tables(runs):
    tdir = os.path.join(RES, "tables"); os.makedirs(tdir, exist_ok=True)
    stats.summary_table(runs).to_csv(os.path.join(tdir, "summary.csv"), index=False)
    kw, dunn = stats.family_tests(runs)
    kw.to_csv(os.path.join(tdir, "kruskal.csv"), index=False)
    dunn.to_csv(os.path.join(tdir, "dunn_holm.csv"), index=False)
    stats.ga_vs_sa(runs).to_csv(os.path.join(tdir, "ga_vs_sa.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["kselect", "main", "sensitivity", "all"], required=True)
    ap.add_argument("--datasets", nargs="+", default=list(data.MAIN_DATASETS),
                    help="kode dataset eksperimen utama (default D1 D2 D3 D4 D5; tambahkan D2b bila perlu)")
    ap.add_argument("--reps", type=int, default=None, help="repetisi (default 30 utama, 10 sensitivity)")
    ap.add_argument("--jobs", type=int, default=1, help="jumlah proses paralel (mis. 4 untuk 4 P-core)")
    ap.add_argument("--budget", type=int, default=config.BUDGET_OFE)
    ap.add_argument("--sens-dataset", default="D1")
    a = ap.parse_args()
    missing = [c for c in a.datasets if not data.dataset_available(c)]
    if missing and a.stage != "sensitivity":
        print(f"Catatan: {missing} belum ada di folder data/. Akan dicoba diunduh dari UCI (perlu internet + ucimlrepo).")
    if a.stage in ("kselect", "all"):
        stage_kselect(a.datasets)
    if a.stage in ("main", "all"):
        stage_main(a.datasets, a.reps or config.N_REPS_MAIN, a.jobs, a.budget)
    if a.stage in ("sensitivity", "all"):
        stage_sensitivity(a.sens_dataset, a.reps or config.N_REPS_SENS, a.jobs, a.budget)
