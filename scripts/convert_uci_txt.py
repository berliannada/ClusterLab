"""Ubah file mentah UCI (.txt / .data) menjadi CSV yang dibaca ClusterLab di folder data/.

Pemakaian (jalankan dari folder ClusterLab):
    python scripts/convert_uci_txt.py --seeds "C:/Downloads/seeds_dataset.txt"
    python scripts/convert_uci_txt.py --heart "C:/Downloads/processed.cleveland.data"
    python scripts/convert_uci_txt.py --wholesale "C:/Downloads/Wholesale customers data.csv"
Argumen boleh dipakai sekaligus atau satu per satu.
"""
import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

SEEDS_COLS = ["area", "perimeter", "compactness", "length_kernel", "width_kernel",
              "asymmetry_coefficient", "length_kernel_groove", "class"]
HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
              "oldpeak", "slope", "ca", "thal", "num"]
WHOLESALE_COLS = ["Channel", "Region", "Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]


def seeds(path):
    # pemisah spasi/tab berapa pun (menangani tab dobel), tanpa header
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    assert df.shape[1] == 8, f"Seeds harus 8 kolom, terbaca {df.shape[1]}"
    df.columns = SEEDS_COLS
    out = os.path.join(DATA, "seeds.csv")
    df.to_csv(out, index=False)
    print(f"Seeds: {df.shape[0]} baris -> {out}")


def heart(path):
    # koma, tanpa header, '?' = missing
    df = pd.read_csv(path, header=None, na_values="?")
    assert df.shape[1] == 14, f"Heart Disease harus 14 kolom, terbaca {df.shape[1]}"
    df.columns = HEART_COLS
    out = os.path.join(DATA, "heart_disease_cleveland.csv")
    df.to_csv(out, index=False)
    print(f"Heart Disease: {df.shape[0]} baris, {int(df.isna().any(axis=1).sum())} baris dengan missing -> {out}")


def wholesale(path):
    sep = r"\s+" if path.lower().endswith(".txt") else ","
    df = pd.read_csv(path, sep=sep, engine="python")
    if list(df.columns) != WHOLESALE_COLS:          # file tanpa header
        df = pd.read_csv(path, sep=sep, header=None, engine="python")
        df.columns = WHOLESALE_COLS
    out = os.path.join(DATA, "wholesale_customers.csv")
    df.to_csv(out, index=False)
    print(f"Wholesale: {df.shape[0]} baris -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds"); ap.add_argument("--heart"); ap.add_argument("--wholesale")
    a = ap.parse_args()
    if a.seeds: seeds(a.seeds)
    if a.heart: heart(a.heart)
    if a.wholesale: wholesale(a.wholesale)
    if not (a.seeds or a.heart or a.wholesale):
        ap.print_help()
