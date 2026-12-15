"""Inisialisasi: K-Means++, centroid acak, k-medoids++, PAM BUILD (5.3, 5.7)."""
from __future__ import annotations

import numpy as np

from .objective import sq_dist


def kmeanspp(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Seeding K-Means++ (Arthur & Vassilvitskii, 2007)."""
    n = X.shape[0]
    C = np.empty((K, X.shape[1]))
    C[0] = X[rng.integers(n)]
    d2 = sq_dist(X, C[:1]).ravel()
    for j in range(1, K):
        tot = d2.sum()
        i = rng.integers(n) if tot <= 0 else rng.choice(n, p=d2 / tot)
        C[j] = X[i]
        d2 = np.minimum(d2, sq_dist(X, C[j:j + 1]).ravel())
    return C


def random_centroids(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Centroid acak: seragam di dalam kotak [min, max] setiap variabel (kandidat random 5.3)."""
    lo, hi = X.min(0), X.max(0)
    return lo + rng.random((K, X.shape[1])) * (hi - lo)


def kmedoidspp(D: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Seeding k-medoids++ (5.7, persamaan 5.13): P(x_i) proporsional D(x_i)^2."""
    n = D.shape[0]
    med = [int(rng.integers(n))]
    dmin = D[:, med[0]].astype(float).copy()
    for _ in range(1, K):
        w = dmin ** 2
        w[med] = 0.0
        tot = w.sum()
        if tot <= 0:
            cand = np.setdiff1d(np.arange(n), med)
            i = int(rng.choice(cand))
        else:
            i = int(rng.choice(n, p=w / tot))
        med.append(i)
        dmin = np.minimum(dmin, D[:, i])
    return np.array(med, dtype=int)


def random_medoids(n: int, K: int, rng: np.random.Generator) -> np.ndarray:
    """K indeks unik tanpa pengembalian (kandidat random 5.3)."""
    return rng.choice(n, size=K, replace=False).astype(int)


def pam_build(D: np.ndarray, K: int) -> np.ndarray:
    """PAM BUILD deterministik (Kaufman & Rousseeuw)."""
    n = D.shape[0]
    first = int(np.argmin(D.sum(0)))
    med = [first]
    dmin = D[:, first].astype(float).copy()
    for _ in range(1, K):
        # gain(h) = sum_i max(dmin_i - D_ih, 0)
        gain = np.maximum(dmin[:, None] - D, 0).sum(0)
        gain[med] = -np.inf
        h = int(np.argmax(gain))
        med.append(h)
        dmin = np.minimum(dmin, D[:, h])
    return np.array(med, dtype=int)
