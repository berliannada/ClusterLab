"""Unduh dataset UCI yang tidak tersedia di scikit-learn ke folder data/.

    pip install ucimlrepo
    python scripts/download_data.py

Breast Cancer (D1) dan Iris (D4) sudah ada di scikit-learn sehingga tidak perlu diunduh.
Bila unduhan gagal (mis. jaringan kampus memblokir), unduh manual dari
https://archive.ics.uci.edu lalu simpan CSV dengan nama dan kolom berikut:

  data/wholesale_customers.csv  : Channel, Region, Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen
  data/heart_disease_cleveland.csv : age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak,
                                     slope, ca, thal, num
  data/seeds.csv                : area, perimeter, compactness, length_kernel, width_kernel,
                                  asymmetry_coefficient, length_kernel_groove, class
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clusterlab import data  # noqa: E402

for code in ("D2", "D3", "D5"):
    path = os.path.join(data.DATA_DIR, data.DATASETS[code]["file"])
    if os.path.exists(path):
        print(f"{code}: sudah ada ({path})")
        continue
    try:
        df = data._download_uci(code)
        print(f"{code}: diunduh, {df.shape[0]} baris x {df.shape[1]} kolom -> {path}")
    except Exception as e:  # noqa: BLE001
        print(f"{code}: GAGAL ({e}). Unduh manual, lihat petunjuk di atas file ini.")
