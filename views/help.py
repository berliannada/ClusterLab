"""Halaman Help / User Manual — cara memakai ClusterLab dan cara membaca hasilnya.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.11; Rancangan Revisi 5 (lampiran User Manual Luaran B).

Isi file:
    BAGIAN 1  Setup halaman dan header
    BAGIAN 2  Isi panduan (daftar bagian per kategori)
    BAGIAN 3  Pencarian kata kunci
    BAGIAN 4  Tab kategori

State sesi: tidak membaca maupun menulis state analisis.
"""
import streamlit as st

from clusterlab import config
from ui_common import card, header, page_setup

# =============================================================================
# BAGIAN 1 — Setup halaman dan header
# =============================================================================
page_setup()
header("Hasil & Bantuan / Help", "Help / User Manual",
       "Panduan langkah demi langkah, penjelasan metode, parameter, metrik, dan pertanyaan umum.")

G, S = config.GA_DEFAULTS, config.SA_DEFAULTS

# =============================================================================
# BAGIAN 2 — Isi panduan
# Setiap entri: (kategori, judul, isi Markdown). Pencarian menyaring judul dan isi.
# =============================================================================
DOCS = [
    ("Memulai", "Alur pemakaian", f"""
1. **Dataset Explorer** — pilih dataset demonstrasi atau unggah CSV/XLSX (maks. 10 MB). Konfirmasi tipe dan peran setiap
   kolom (fitur, label, ID, abaikan), centang **log1p** untuk variabel yang sangat menceng, lalu klik **Terapkan preprocessing**.
   Aplikasi menetapkan skenario S1-S5 (Tabel 3.1).
2. **Optimal K** — hitung Elbow (Kneedle), Silhouette, dan DBI pada rentang K. Rekomendasi K\\* memakai aturan konsensus:
   modus kandidat; bila seri, Silhouette tertinggi. Konfirmasi K.
3. **Clustering Configuration** — pilih metode, budget OFE, seed, repetisi, dan (opsional) parameter GA/SA.
4. **Optimization Lab** — jalankan semua metode atau satu metode; progres OFE tampil selama run.
5. **Cluster Visualization** dan **Method Comparison** — telaah partisi dan bandingkan metode di dalam keluarga.
6. **Experiment Log** dan **Export & Report** — telusuri dan unduh hasil.
"""),
    ("Memulai", "Mode Demo", """
Tombol **Jalankan Mode Demo** di Home memuat Seeds (atau Iris bila Seeds belum diunduh), menetapkan K\\* otomatis,
lalu menjalankan semua metode dengan 5 repetisi, budget 1.000 OFE, dan stagnation stop aktif. Cocok untuk presentasi.
"""),
    ("Memulai", "Sesi interaktif vs eksperimen offline", """
Run di aplikasi bersifat **interaktif** dan dapat memakai stagnation stop. Hasil untuk laporan berasal dari
`experiment_runner.py` (30 repetisi, tepat 5.000 OFE, tanpa stagnasi) dan dibaca dari folder `results/`.
Kedua sumber selalu diberi label dan tidak pernah digabung dalam satu tabel atau uji.
"""),
    ("Metode", "Enam metode dan dua keluarga", """
| Metode | Keluarga | Representasi | Objective |
|---|---|---|---|
| K-Means | K-Means | centroid (Lloyd, K-Means++) | SSE |
| GA-K-Means | K-Means | populasi matriks centroid K × p | SSE setelah decoding |
| SA-K-Means | K-Means | satu matriks centroid, Adaptive Step | SSE setelah decoding |
| PAM (K-Medoids) | K-Medoids | medoid (BUILD/k-medoids++ + SWAP) | total distance |
| GA-K-Medoids | K-Medoids | populasi himpunan K medoid | total distance |
| SA-K-Medoids | K-Medoids | satu himpunan K medoid, radius tetangga ρ | total distance |

SSE dan total distance adalah objective yang berbeda, sehingga metode hanya dibandingkan di dalam keluarganya.
"""),
    ("Metode", "Decoding (4.4) dan budget OFE", f"""
Setiap evaluasi GA/SA-K-Means = assignment ke centroid terdekat → centroid diganti rata-rata cluster → SSE dihitung;
dihitung **1 OFE**. Setiap run GA/SA memakai budget {config.BUDGET_OFE:,} OFE. Generasi terakhir GA boleh parsial dan
sisa OFE SA dijalankan pada suhu akhir, sehingga total tepat sama dengan budget.
"""),
    ("Metode", "Stagnation stop", f"""
Hanya pada mode interaktif: GA berhenti bila {config.INTERACTIVE_STAGNATION['ga']} generasi tanpa perbaikan, SA bila
{config.INTERACTIVE_STAGNATION['sa']:,} iterasi tanpa perbaikan. Pada eksperimen laporan stagnation stop dimatikan (12.5).
"""),
    ("Metode", "Data campuran dan jarak Gower", """
Bila data memuat variabel ordinal atau nominal (skenario S2/S3), rata-rata tidak bermakna sehingga hanya keluarga
K-Medoids dengan jarak Gower yang dijalankan. Proyeksi 2D memakai MDS klasik, bukan PCA. DBI dan CHI tidak berlaku.
"""),
    ("Parameter", "Parameter Genetic Algorithm", f"""
| Parameter | Default | Keterangan |
|---|---|---|
| Population size N | {G['pop_size']} | ukuran populasi |
| Elitism | 10 % | elite tidak dievaluasi ulang |
| Tournament size | {G['tournament_size']} | seleksi turnamen |
| Crossover p_c | {G['p_crossover']} | arithmetic + Hungarian (K-Means), irisan (K-Medoids) |
| Mutation p_m | {G['p_mutation']} | per koordinat (K-Means), per individu (K-Medoids) |
| Mutation strength σ | {G['sigma']} | GA-K-Means, skala data terstandardisasi |
| Radius tetangga ρ | {G['rho']} | GA-K-Medoids (5.12) |
"""),
    ("Parameter", "Parameter Simulated Annealing", f"""
| Parameter | Default | Keterangan |
|---|---|---|
| Initial acceptance χ₀ | {S['chi0']} | kalibrasi T₀ dari 100 tetangga (5.4) |
| T_min | 10⁻³ · T₀ | suhu akhir (5.5) |
| Iterations per temperature L_T | {S['L_T']} | L dan α dihitung dari budget (5.6-5.7) |
| Adaptive step multiplier m | {S['step_multiplier']} | s₀ = 0,10 · m, target acceptance 0,20-0,40 (5.5) |
| Radius tetangga ρ | {S['rho']} | SA-K-Medoids (5.12) |
"""),
    ("Parameter", "Level sensitivity (OFAT)", """
Setiap faktor diuji pada tiga level dengan kolom tengah = default; faktor lain tetap default. GA: N (20/50/100),
p_c (0,60/0,80/0,95), p_m (0,01/0,10/0,20), σ (0,05/0,10/0,20) atau ρ (0,05/0,20/1,00). SA: χ₀ (0,50/0,80/0,95),
L_T (25/50/100), m (0,5/1,0/2,0) atau ρ (0,05/0,20/1,00).
"""),
    ("Metrik & interpretasi", "Ukuran utama", """
- **Objective**: SSE (keluarga K-Means) atau total distance (keluarga K-Medoids); lebih kecil lebih baik.
- **Gap (%)** terhadap J\\* (objective terbaik semua run dalam keluarga dan dataset yang sama), persamaan 7.1.
- **Hit rate**: proporsi run dengan Gap ≤ 0,1 % (7.2).
- **OFE ke Gap ≤ 1 %**: seberapa cepat metode mendekati J\\* (dari kurva konvergensi, resolusi 10 OFE).
"""),
    ("Metrik & interpretasi", "Uji statistik", """
- **Kruskal-Wallis + Dunn (koreksi Holm)**: baseline vs GA vs SA di dalam satu keluarga.
- **Wilcoxon rank-sum + Vargha-Delaney A12**: GA vs SA. A12 > 0,5 berarti GA cenderung menghasilkan objective lebih kecil;
  |A12 − 0,5| < 0,06 dapat diabaikan, < 0,14 kecil, < 0,21 sedang, selebihnya besar.
- **Uji Fisher**: perbedaan hit rate GA vs SA. **p_holm**: koreksi Holm lintas dataset.
"""),
    ("Metrik & interpretasi", "Metrik validasi (sekunder)", """
- **Silhouette** (lebih besar lebih baik), **DBI** (lebih kecil lebih baik), **CHI** (lebih besar lebih baik).
  Pada data campuran hanya Silhouette berbasis Gower yang dihitung.
- **ARI/NMI**: kesesuaian dengan label referensi; hanya pengecekan akhir, tidak dipakai memilih K maupun clustering.
"""),
    ("Batas data", "Batas unggahan (3.7)", """
| Batas | NORMAL | WARNING | BLOCKED |
|---|---|---|---|
| Jumlah fitur p | 2-10 | 11-30 | < 2 atau > 30 |
| Jumlah observasi n | ≤ 2.000 | 2.001-5.000 | > 5.000 (gunakan sampling) |
| Ukuran file | ≤ 5 MB | 5-10 MB | > 10 MB |
| K | 2-10 | 11-15 | > 15 atau K ≥ n |
"""),
    ("Batas data", "Skenario S1-S5 (Tabel 3.1)", """
- **S1** numerik penuh: keenam metode, Euclidean setelah Z-score.
- **S2** diskrit bernilai sedikit (≤ 7 nilai): diperlakukan ordinal, keluarga K-Medoids; dapat dipaksa kontinu.
- **S3** campuran: keluarga K-Medoids dengan jarak Gower.
- **S4** kategorik murni: tidak didukung (BLOCKED).
- **S5** kolom tidak valid (ID/label/teks) sebagai fitur: BLOCKED sampai dikeluarkan.
"""),
    ("FAQ", "Mengapa K-Means dinonaktifkan?", """
Data memuat variabel ordinal/nominal (S2/S3). Rata-rata tidak bermakna sehingga dipakai keluarga K-Medoids dengan jarak
Gower. Pada S2 variabel diskrit dapat dipaksa diperlakukan kontinu di tab Preprocessing.
"""),
    ("FAQ", "Mengapa hasil di aplikasi berbeda dengan laporan?", """
Laporan memakai experiment_runner.py (30 repetisi, 5.000 OFE, tanpa stagnasi). Pilih sumber "eksperimen offline" di
Method Comparison untuk melihat hasil tersebut.
"""),
    ("FAQ", "Mengapa tidak ada tombol Stop?", """
Streamlit tidak dapat menghentikan perhitungan yang sedang berjalan secara andal. Kurangi repetisi atau budget, atau
aktifkan stagnation stop, bila run terasa lama.
"""),
    ("FAQ", "Run terasa lambat", """
Kurangi repetisi atau budget, gunakan Mode Demo di Home, atau jalankan eksperimen besar secara offline.
"""),
]
CATS = ["Memulai", "Metode", "Parameter", "Metrik & interpretasi", "Batas data", "FAQ"]

# =============================================================================
# BAGIAN 3 — Pencarian kata kunci
# Bila kotak pencarian diisi, tampilkan semua bagian yang cocok dari kategori mana pun.
# =============================================================================
q = st.text_input("Cari di panduan", placeholder="mis. Gower, hit rate, stagnasi").strip().lower()
if q:
    hits = [d for d in DOCS if q in d[1].lower() or q in d[2].lower()]
    st.markdown(f'<div class="cl-small">{len(hits)} bagian cocok dengan "{q}".</div>', unsafe_allow_html=True)
    for cat, title, body in hits:
        with card():
            st.markdown(f'<div class="cl-small">{cat}</div>', unsafe_allow_html=True)
            st.markdown(f"**{title}**")
            st.markdown(body)
    st.stop()

# =============================================================================
# BAGIAN 4 — Tab kategori (FAQ sebagai expander)
# =============================================================================
tabs = st.tabs(CATS)
for tab, cat in zip(tabs, CATS):
    with tab:
        for _, title, body in [d for d in DOCS if d[0] == cat]:
            if cat == "FAQ":
                with st.expander(title):
                    st.markdown(body)
            else:
                with card():
                    st.markdown(f"**{title}**")
                    st.markdown(body)
