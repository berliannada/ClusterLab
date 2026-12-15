# ClusterLab: Metaheuristic Clustering Optimization Studio

Implementasi Rancangan Aplikasi & Desain Eksperimen **Revisi 5** (Proyek Statistika Komputasi Intensif, Luaran B).
ClusterLab membandingkan **K-Means, PAM, GA-K-Means, SA-K-Means, GA-K-Medoids, dan SA-K-Medoids** pada dataset,
preprocessing, dan K yang sama, dengan budget **5.000 OFE** per run GA/SA.

## Struktur folder

```
ClusterLab/
├── app.py                      # titik masuk: konfigurasi halaman, sidebar navy, navigasi berkelompok
├── ui_common.py                # design system dan komponen UI bersama
├── views/                      # 11 halaman aplikasi, satu file per halaman
├── assets/                     # wordmark teks dan ikon sidebar (SVG)
├── .streamlit/config.toml      # tema (warna, font, radius, sidebar) dan batas unggahan
├── clusterlab/                 # paket inti analisis (tanpa Streamlit)
├── experiment_runner.py        # eksperimen offline lewat command line
├── notebooks/                  # notebook eksperimen lengkap
├── scripts/                    # unduh dataset UCI / ubah file .txt UCI ke CSV
├── tests/test_core.py          # uji unit
├── docs/screenshots/           # tangkapan layar 11 halaman
├── data/                       # CSV dataset UCI (diisi oleh scripts/)
└── results/                    # hasil eksperimen (dibaca aplikasi)
```

## Peta kode

| File | Peran | Bagian rancangan |
|---|---|---|
| `app.py` | Konfigurasi halaman, wordmark, navigasi `st.navigation` empat kelompok, panel sesi di sidebar | Brief v3 §5.1-5.3 |
| `ui_common.py` | Warna antarmuka, warna metode dan cluster, header halaman, badge status, kartu, empty state, tabel berformat, template grafik Plotly, pencatatan run | Brief v3 §4, §5, §7; Rancangan 12.3, 12.5 |
| `views/home.py` | Hero, angka ringkas dari state nyata, alur kerja 01-06, run terakhir, Mode Demo | Brief v3 §6.1; Rancangan 12.7 |
| `views/dataset_explorer.py` | Sumber data, ringkasan, tab pratinjau / variabel & tipe / preprocessing, panel validasi, skenario S1-S5 | Brief v3 §6.2; Rancangan 3.3, 3.4, 3.7, Tabel 3.1 |
| `views/optimal_k.py` | Rentang K, tiga grafik indeks, rekomendasi K* (konsensus), konfirmasi K | Brief v3 §6.3; Rancangan 6.3 (6.1-6.2) |
| `views/configuration.py` | Kartu metode per keluarga, pengaturan run, parameter lanjutan GA/SA, estimasi beban | Brief v3 §6.4; Rancangan 5.1, 5.2, 5.5, 5.12, 12.5 |
| `views/optimization_lab.py` | Kontrol run, kartu status Ready/Running/Completed/Failed dari callback OFE, konvergensi, boxplot per keluarga | Brief v3 §6.5; Rancangan 12.4, 12.5 |
| `views/cluster_visualization.py` | Pemilihan run, PCA (numerik) / MDS (Gower), ukuran dan profil cluster, pengecekan label | Brief v3 §6.6; Rancangan 7.3 |
| `views/method_comparison.py` | Sumber hasil, pemilih keluarga, hasil kunci, tab kualitas / konvergensi / metrik validasi / uji statistik | Brief v3 §6.7, §7; Rancangan 7.3, 7.4 |
| `views/sensitivity.py` | Sumber offline atau batch, satu faktor per tampilan, grafik respons dan boxplot, p-value Kruskal-Wallis | Brief v3 §6.8; Rancangan Bab 8 |
| `views/experiment_log.py` | Filter, tabel log, detail run, aksi "Buka di Cluster Visualization" dan "Pakai konfigurasi ini lagi" | Brief v3 §6.9; Rancangan 12.3 |
| `views/export_report.py` | Kartu ekspor CSV, Excel, Markdown, HTML, JSON untuk sesi dan hasil offline | Brief v3 §6.10 |
| `views/help.py` | Pencarian, tab kategori, tabel parameter dan metrik, FAQ | Brief v3 §6.11 |
| `clusterlab/config.py` | Default GA/SA, level sensitivity, batas data | Rancangan 5.1, 5.2, 8, 3.7 |
| `clusterlab/data.py` | Dataset, tipe variabel, skenario S1-S5, preprocessing, jarak Gower | Rancangan 3.3, 3.4, Tabel 3.1 |
| `clusterlab/objective.py` | SSE, decoding Maulik & Bandyopadhyay, total distance, penghitung OFE | Rancangan 4.1-4.5, 12.4 |
| `clusterlab/init.py` | K-Means++, k-medoids++, PAM BUILD, kandidat acak | Rancangan 5.3, 5.7 |
| `clusterlab/baselines.py` | K-Means (Lloyd) dan PAM (BUILD/SWAP) | Rancangan 7.2 |
| `clusterlab/ga.py` | GA-K-Means, GA-K-Medoids | Rancangan 5.1, 5.6, 5.12 |
| `clusterlab/sa.py` | SA-K-Means (Adaptive Step), SA-K-Medoids (radius rho) | Rancangan 5.2, 5.4-5.10 |
| `clusterlab/metrics.py` | Silhouette, DBI, CHI, ARI, NMI, gap, hit rate, A12 | Rancangan 7.1-7.3 |
| `clusterlab/kselect.py` | Penentuan K*: Elbow-Kneedle, Silhouette, DBI, konsensus | Rancangan 6.3 |
| `clusterlab/experiment.py` | Run tunggal, eksperimen utama, sensitivity, simpan/muat hasil | Rancangan 7.2, 8 |
| `clusterlab/stats.py` | Ringkasan, Kruskal-Wallis + Dunn-Holm, Wilcoxon + A12, Fisher, Holm | Rancangan 7.4 |
| `experiment_runner.py` | Eksperimen offline (K*, 810 run, 420 run) tanpa stagnasi | Rancangan 7.2, 8, 12.5 |
| `scripts/download_data.py` | Unduh Wholesale, Heart Disease, Seeds dari UCI | Rancangan 3.1 |
| `scripts/convert_uci_txt.py` | Ubah file mentah UCI (.txt/.data) ke CSV | Rancangan 3.1 |

Komentar di kode merujuk nomor bagian dan persamaan di dokumen rancangan, misalnya `(4.4)` atau `(5.12)`.

## Instalasi

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_data.py   # perlu internet; Breast Cancer & Iris sudah ada di scikit-learn
# atau, bila sudah mengunduh file mentah UCI (.txt/.data):
python scripts/convert_uci_txt.py --seeds seeds_dataset.txt --heart processed.cleveland.data --wholesale "Wholesale customers data.csv"
python -m pytest -q               # opsional: uji unit
```

## Menjalankan eksperimen untuk laporan

Urutan ini mengikuti protokol 7.2. Stagnation stop selalu mati sehingga setiap run GA/SA memakai tepat 5.000 OFE.

```bash
python experiment_runner.py --stage kselect             # 1. tetapkan dan kunci K* (results/k_star.json)
python experiment_runner.py --stage main --jobs 4       # 2. 810 run eksperimen utama
python experiment_runner.py --stage sensitivity --jobs 4  # 3. 420 run OFAT pada Breast Cancer
```

Atau buka `notebooks/ClusterLab_Eksperimen.ipynb`, set `QUICK = False`, lalu *Run All*. Notebook juga membuat
gambar (`results/figures/`) dan file Excel tabel Bab IV (`results/ClusterLab_hasil_eksperimen.xlsx`).

Hasil berupa `results/main_runs.csv`, `results/main_curves.npz`, `results/sensitivity_runs.csv`, dan tabel di
`results/tables/`. Isikan nilai K* ke Tabel 3.6 laporan.

## Menjalankan aplikasi

```bash
streamlit run app.py
```

Navigasi di sidebar dikelompokkan: WORKSPACE (Home), PERSIAPAN DATA (Dataset Explorer, Optimal K),
ANALISIS CLUSTERING (Clustering Configuration, Optimization Lab, Cluster Visualization, Method Comparison,
Parameter Sensitivity), dan HASIL & BANTUAN (Experiment Log, Export & Report, Help).
Tangkapan layar setiap halaman ada di `docs/screenshots/` (diambil dengan Mode Demo pada Iris dan hasil offline
kecil untuk Breast Cancer dan Iris, 5 repetisi; bukan hasil laporan).
Bila folder `results/` berisi hasil eksperimen, halaman Method Comparison dan Parameter Sensitivity dapat
menampilkannya langsung (cocok untuk demo tanpa menjalankan ulang 1.230 run).

## Deploy ke Streamlit Community Cloud

1. Push folder ini ke GitHub, termasuk `data/*.csv` dan `results/` hasil eksperimen.
2. Di share.streamlit.io pilih repo, branch, dan file utama `app.py`.
3. Batas unggahan 10 MB sudah diatur di `.streamlit/config.toml`.

## Catatan implementasi

- **OFE.** Satu OFE = satu evaluasi kandidat. Untuk GA/SA-K-Means satu OFE mencakup assignment, update centroid ke
  rata-rata, dan perhitungan SSE (4.4). Evaluasi ulang setelah repair cluster kosong dihitung OFE tambahan.
  Baseline: satu iterasi Lloyd = 1 OFE; satu iterasi SWAP PAM = 1 OFE.
- **GA.** Generasi terakhir boleh parsial agar total tepat 5.000 OFE (N = 20: sisa 12; N = 100: sisa 40).
- **SA.** Level suhu dihitung dari penghitung OFE (5.8); sisa OFE setelah L level dijalankan pada T_min.
- **Kandidat "centroid acak"** pada Hybrid Initialization dibangkitkan seragam di dalam kotak [min, max] setiap fitur.
- **Kurva konvergensi** disimpan per 10 OFE sehingga "OFE untuk mencapai Gap ≤ 1 %" beresolusi 10 OFE.
