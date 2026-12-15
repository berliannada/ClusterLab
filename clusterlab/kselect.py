"""Penentuan K dengan indeks internal (Bab 6, prosedur 6.3, persamaan 6.1-6.2).

Label tidak dipakai sama sekali di modul ini.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from . import config
from .baselines import pam


def kneedle(ks, W) -> int:
    """Titik siku kurva menurun-cembung dengan Kneedle (Satopaa dkk., 2011).

    x dan W dinormalisasi ke [0,1]; titik siku = argmax[(1 - W_n) - x_n].
    """
    ks = np.asarray(ks, float)
    W = np.asarray(W, float)
    if len(ks) < 3 or np.ptp(W) == 0:
        return int(ks[0])
    xn = (ks - ks.min()) / np.ptp(ks)
    wn = (W - W.min()) / np.ptp(W)
    diff = (1 - wn) - xn
    return int(ks[int(np.argmax(diff))])


def index_table(data, k_range=config.K_RANGE, seed: int = 0) -> pd.DataFrame:
    """Hitung W(K), Silhouette, dan DBI untuk setiap K (6.3 langkah 1-3)."""
    rows = []
    for K in k_range:
        if K >= data.n:
            break
        if data.distance == "euclidean":
            km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(data.X)
            lab = km.labels_
            rows.append(dict(K=K, W=float(km.inertia_), silhouette=float(silhouette_score(data.X, lab)),
                             dbi=float(davies_bouldin_score(data.X, lab))))
        else:
            D = data.distance_matrix()
            r = pam(D, K, seed=seed, init="build")
            sil = float(silhouette_score(D, r.labels, metric="precomputed")) if len(np.unique(r.labels)) > 1 else np.nan
            rows.append(dict(K=K, W=float(r.objective), silhouette=sil, dbi=np.nan))
    return pd.DataFrame(rows)


def consensus_k(tab: pd.DataFrame, use=None) -> dict:
    """Konsensus 6.3 langkah 4 (persamaan 6.2).

    K* = modus {K_Sil, K_DBI, K_Elb}; bila tidak ada modus tunggal, pilih kandidat dengan
    Silhouette tertinggi; bila masih seri, K terkecil. Pada jalur Gower DBI tidak dihitung.
    """
    cands = {"Silhouette": int(tab.loc[tab["silhouette"].idxmax(), "K"]),
             "Elbow (Kneedle)": kneedle(tab["K"], tab["W"])}
    if tab["dbi"].notna().any():
        cands["DBI"] = int(tab.loc[tab["dbi"].idxmin(), "K"])
    if use:                                  # mode Manual Index: hanya indeks yang dipilih pengguna
        cands = {k: v for k, v in cands.items() if k in use} or cands
    cnt = Counter(cands.values())
    top = cnt.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        k_star, rule = top[0][0], "modus"
    else:
        tied = sorted(k for k, c in top if c == top[0][1])
        sil = tab.set_index("K")["silhouette"]
        best = max(sil[k] for k in tied)
        k_star = min(k for k in tied if sil[k] == best)
        rule = "seri, dipilih Silhouette tertinggi"
    return dict(K_star=int(k_star), candidates=cands, rule=rule)


def select_k(data, k_range=config.K_RANGE, seed: int = 0):
    tab = index_table(data, k_range, seed)
    return tab, consensus_k(tab)
