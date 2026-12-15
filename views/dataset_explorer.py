"""Halaman Dataset Explorer — memilih dataset dan menentukan variabel mana yang masuk clustering, serta caranya.

Bagian rancangan yang diwujudkan: Brief v3 Bagian 6.2; Rancangan Revisi 5 Bagian 3.3 (preprocessing),
3.4 (tipe variabel dan Gower), 3.7 (batas data), Tabel 3.1 (skenario S1-S5).

Isi file:
    BAGIAN 1  Setup halaman dan header
    BAGIAN 2  Sumber data (dataset demonstrasi atau unggah CSV/XLSX)
    BAGIAN 3  Ringkasan dataset
    BAGIAN 4  Tab: pratinjau data, variabel & tipe, preprocessing
    BAGIAN 5  Panel validasi (batas data + skenario) dan tombol Terapkan preprocessing
    BAGIAN 6  Hasil preprocessing dan langkah berikutnya

State sesi: membaca prep; menulis prep, K, k_table, k_cons (K direset karena dataset berubah).
"""
import numpy as np
import pandas as pd
import streamlit as st

from clusterlab import config, data
from ui_common import (available_samples, badge, card, data_context, header, kpi_row, link, load_sample, page_setup,
                       section, show_scenario)

# =============================================================================
# BAGIAN 1 — Setup halaman dan header
# =============================================================================
page_setup()
ss = st.session_state
header("Persiapan Data / Dataset Explorer", "Dataset Explorer",
       "Pilih dataset, lalu tentukan variabel yang masuk analisis beserta tipe dan transformasinya.",
       data_context() if ss.prep is not None else None)

# =============================================================================
# BAGIAN 2 — Sumber data
# Dataset demonstrasi memakai konfigurasi rancangan (tipe, peran, log1p); unggahan memakai tebakan
# awal clusterlab.data.infer_types yang dikonfirmasi pengguna di tab "Variabel & tipe".
# =============================================================================
df, types0, roles0, trans0, name, code = None, None, None, {}, None, ""
with card():
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        src = st.radio("Sumber data", ["Dataset demonstrasi", "Unggah CSV/XLSX"], horizontal=True)
    with c2:
        if src == "Dataset demonstrasi":
            samples = available_samples()
            missing_ds = [c for c in data.DATASETS if c not in samples]
            code = st.selectbox("Dataset demonstrasi", list(samples), format_func=lambda c: f"{c} · {samples[c]}")
            if missing_ds:
                st.caption(f"Belum tersedia: {', '.join(missing_ds)}. Lihat Home untuk cara mengunduh.")
        else:
            up = st.file_uploader("File CSV atau XLSX (maks. 10 MB)", type=["csv", "xlsx"])
    if src == "Dataset demonstrasi":
        df, types0, roles0, trans0 = load_sample(code)
        name = data.DATASETS[code]["name"]
    elif up is not None:
        mb = up.size / 1024 ** 2
        f_stat = data.limit_status("file_mb", mb)
        st.markdown(f'<div class="cl-small">Ukuran file {mb:.2f} MB &nbsp;{badge(f_stat)}</div>',
                    unsafe_allow_html=True)
        if f_stat == "BLOCKED":
            st.error("File melebihi 10 MB (batas 3.7). Kurangi ukuran file atau ambil sampel lebih dulu.")
        else:
            df = data.read_upload(up.getvalue(), up.name)
            types0, roles0 = data.infer_types(df)
            name, code = up.name, "UPLOAD"

if df is None:
    st.info("Pilih dataset demonstrasi atau unggah file untuk mulai.")
    st.stop()

# =============================================================================
# BAGIAN 4 (bagian atas) — Tab kerja
# Editor tipe dibuat lebih dulu agar ringkasan di BAGIAN 3 memakai pilihan terbaru pengguna.
# =============================================================================
st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
summary_slot = st.container()          # BAGIAN 3 diisi setelah editor membaca pilihan pengguna
tab_prev, tab_var, tab_prep = st.tabs(["Pratinjau data", "Variabel & tipe", "Preprocessing"])

with tab_var:
    st.markdown('<div class="cl-small">Tipe menentukan jalur metode (3.4): diskrit dengan ≤ 7 nilai unik diperlakukan '
                'ordinal. Kolom berperan <b>label</b> hanya dipakai untuk ARI/NMI di akhir dan tidak masuk matriks '
                'fitur.</div>', unsafe_allow_html=True)
    prof = pd.DataFrame({
        "kolom": df.columns.astype(str),
        "dtype": [str(t) for t in df.dtypes],
        "nilai unik": [df[c].nunique() for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "skewness": [float(df[c].skew()) if pd.api.types.is_numeric_dtype(df[c]) else np.nan for c in df.columns],
        "peran": [roles0.get(c, "abaikan") for c in df.columns],
        "tipe": [types0.get(c, "nominal") for c in df.columns],
        "log1p": [trans0.get(c) == "log1p" for c in df.columns],
    })
    edited = st.data_editor(
        prof, hide_index=True, width="stretch", key=f"editor_{code}_{name}",
        disabled=["kolom", "dtype", "nilai unik", "missing", "skewness"],
        column_config={
            "peran": st.column_config.SelectboxColumn(options=list(data.ROLE_CHOICES), help="fitur / label / ID / abaikan"),
            "tipe": st.column_config.SelectboxColumn(options=list(data.TYPE_CHOICES)),
            "log1p": st.column_config.CheckboxColumn(help="ln(1+x) untuk variabel kontinu non-negatif yang sangat menceng"),
            "skewness": st.column_config.NumberColumn(format="%.2f"),
        },
    )

cols = list(df.columns)
types = {c: t for c, t in zip(cols, edited["tipe"])}
roles = {c: r for c, r in zip(cols, edited["peran"])}
transforms = {c: "log1p" for c, l in zip(cols, edited["log1p"]) if l}
feats = [c for c in cols if roles[c] == "fitur"]
labels_ = [c for c in cols if roles[c] == "label"]
ignored = [c for c in cols if roles[c] in ("ID", "abaikan")]

with tab_var:
    # Ringkasan eksplisit kolom mana yang masuk clustering (Brief v3 Bagian 6.2).
    st.markdown(f'<div class="cl-muted"><b>{len(feats)} fitur masuk analisis</b> · label: '
                f'{", ".join(map(str, labels_)) or "tidak ada"} · diabaikan: {", ".join(map(str, ignored)) or "tidak ada"}'
                f'</div>', unsafe_allow_html=True)

# =============================================================================
# BAGIAN 3 — Ringkasan dataset
# =============================================================================
with summary_slot:
    kpi_row([("Observasi", f"{len(df):,}", None), ("Fitur dipilih", f"{len(feats)}", f"dari {df.shape[1]} kolom"),
             ("Missing (sel)", f"{int(df.isna().sum().sum()):,}", None),
             ("Baris duplikat", f"{int(df.duplicated().sum()):,}", "dicatat, tidak dihapus")])

with tab_prev:
    st.dataframe(df.head(50), width="stretch", height=320)
    st.caption(f"Menampilkan 50 baris pertama dari {len(df):,}.")

with tab_prep:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        missing_rule = st.radio("Penanganan missing value", ["drop", "impute"], horizontal=True,
                                format_func=lambda x: "Hapus baris" if x == "drop" else "Imputasi median/modus")
        # Saran log1p (3.3 langkah 8): min >= 0 dan skewness > 2; tidak diterapkan otomatis.
        sugg = [s for s in data.skew_suggestions(df, [c for c in feats if types[c] == "kontinu"]) if s[0] not in transforms]
        if sugg:
            st.info("Saran log1p (min ≥ 0 dan skewness > 2): " + ", ".join(f"{c} ({s:.1f})" for c, s in sugg)
                    + ". Centang kolom log1p di tab Variabel & tipe untuk menerapkannya.")
        elif transforms:
            st.markdown(f'<div class="cl-small">log1p diterapkan pada: {", ".join(map(str, transforms))}.</div>',
                        unsafe_allow_html=True)
    with c2:
        # Skenario S2: diskrit bernilai sedikit dapat dipaksa kontinu; pilihan dicatat di log.
        low_disc = [c for c in feats if types[c] == "diskrit" and df[c].nunique() <= config.ORDINAL_UNIQUE_MAX]
        force = set(st.multiselect("Perlakukan sebagai kontinu (skenario S2)", low_disc,
                                   help="Mengaktifkan keluarga K-Means untuk variabel diskrit bernilai sedikit; dicatat di log.",
                                   disabled=not low_disc,
                                   placeholder="tidak ada variabel diskrit ≤ 7 nilai" if not low_disc else "pilih variabel"))
        n_stat0 = data.limit_status("n", len(df))
        sample_n = None
        if n_stat0 != "NORMAL":
            sample_n = st.number_input("Sampling acak (seed 123)", 100, 5000, min(len(df), 2000), step=100,
                                       help="Dipakai bila n melebihi 2.000 (WARNING) atau 5.000 (BLOCKED).")

# =============================================================================
# BAGIAN 5 — Panel validasi dan tombol utama
# Selalu terlihat di atas tombol, agar status batas dan skenario tidak tersembunyi di dalam tab.
# =============================================================================
section("Validasi")
p_stat, n_stat = data.limit_status("p", len(feats)), data.limit_status("n", len(df))
scen = data.check_scenario(df, types, roles, force)
with card():
    st.markdown(f'Jumlah fitur p = <b>{len(feats)}</b> &nbsp;{badge(p_stat)} &nbsp;&nbsp;&nbsp; '
                f'Jumlah observasi n = <b>{len(df):,}</b> &nbsp;{badge(n_stat)}', unsafe_allow_html=True)
    show_scenario(scen)
    blocked = scen.status == "BLOCKED" or p_stat == "BLOCKED" or (n_stat == "BLOCKED" and not sample_n)
    confirm = True
    if "WARNING" in (p_stat, n_stat):
        confirm = st.checkbox("Saya memahami peringatan batas data dan ingin melanjutkan")
    if blocked:
        st.markdown('<div class="cl-small">Perbaiki status BLOCKED di atas untuk melanjutkan.</div>',
                    unsafe_allow_html=True)
    apply = st.button("Terapkan preprocessing", type="primary", disabled=blocked or not confirm)

if apply:
    work = df.sample(int(sample_n), random_state=123).reset_index(drop=True) if sample_n and sample_n < len(df) else df
    with st.spinner("Preprocessing..."):
        prep = data.preprocess(work, types, roles, transforms, missing=missing_rule, force_continuous=force,
                               name=name, code=code)
        if prep.distance == "euclidean" and len(prep.frame) <= 5000:
            prep.distance_matrix()      # matriks jarak untuk keluarga K-Medoids, dihitung sekali
    if sample_n and sample_n < len(df):
        prep.notes.insert(0, f"Sampling acak {sample_n} dari {len(df)} baris (seed 123).")
    ss.prep, ss.K, ss.k_table, ss.k_cons = prep, None, None, None
    st.success(f"Dataset aktif: {prep.name} · n = {prep.n}, p = {prep.p}, {prep.scenario.code}, jarak {prep.distance}. "
               "K direset karena dataset berubah.")

# =============================================================================
# BAGIAN 6 — Hasil preprocessing dan langkah berikutnya
# =============================================================================
prep = ss.get("prep")
if prep is not None:
    section("Hasil preprocessing", "Catatan ini ikut tersimpan di Experiment Log dan konfigurasi ekspor.")
    with card():
        for nt in prep.notes:
            st.markdown(f"- {nt}")
        if prep.X is not None:
            with st.expander("Pratinjau matriks fitur setelah preprocessing (5 baris)"):
                st.dataframe(pd.DataFrame(prep.X[:5], columns=prep.features).round(3), width="stretch")
        link("optimal_k", "Lanjut ke Optimal K")
