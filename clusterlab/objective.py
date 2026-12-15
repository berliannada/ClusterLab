"""Fungsi objektif, decoding Maulik & Bandyopadhyay, dan penghitung OFE (4.3, 4.4, 12.4).

Satu OFE = satu evaluasi lengkap satu kandidat. Untuk keluarga K-Means, satu OFE
mencakup assignment (4.3), update centroid ke rata-rata (4.4), dan perhitungan SSE (4.5).
Evaluasi ulang setelah repair cluster kosong dihitung sebagai OFE tambahan.
"""
from __future__ import annotations

import numpy as np

from . import config


class BudgetExhausted(Exception):
    """Dilempar ketika penghitung OFE sudah mencapai budget."""


class OFECounter:
    """Penghitung OFE + kurva best-so-far.

    - `charge()` dipanggil sekali per evaluasi; melempar BudgetExhausted bila budget habis.
    - best-so-far direkam pada setiap OFE (kurva konvergensi 7.2 langkah 7).
    """

    def __init__(self, budget: int = config.BUDGET_OFE, callback=None, callback_every: int = 250):
        self.budget = int(budget)
        self.used = 0
        self.best = np.inf
        self.curve = np.full(self.budget, np.nan)
        self.callback = callback
        self.callback_every = callback_every

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def charge(self):
        if self.used >= self.budget:
            raise BudgetExhausted
        self.used += 1

    def record(self, value: float):
        if value < self.best:
            self.best = value
        self.curve[self.used - 1] = self.best
        if self.callback is not None and (self.used % self.callback_every == 0 or self.used == self.budget):
            self.callback(self.used, self.budget, self.best)

    def curve_sampled(self, step: int = config.CURVE_STEP) -> np.ndarray:
        """Kurva best-so-far pada OFE = step, 2*step, ... (diisi maju bila kosong)."""
        c = self.curve[: self.used].copy()
        if len(c) == 0:
            return c
        # forward-fill (OFE tanpa record, mis. repair, mengikuti nilai sebelumnya)
        mask = np.isnan(c)
        if mask.any():
            idx = np.where(~mask, np.arange(len(c)), 0)
            np.maximum.accumulate(idx, out=idx)
            c = c[idx]
        return c[step - 1:: step]


# =============================================================================
# Keluarga K-Means
# =============================================================================
def sq_dist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Jarak kuadrat n x K memakai ||x||^2 - 2 x.c + ||c||^2 (cepat untuk K besar)."""
    d = (X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)[None, :]
    np.maximum(d, 0, out=d)
    return d


def sse(X: np.ndarray, C: np.ndarray) -> float:
    """J(C) = sum_i min_j ||x_i - c_j||^2   (4.1)."""
    return float(sq_dist(X, C).min(1).sum())


def _repair_empty(X, C, labels, d):
    """Repair 5.4: centroid cluster kosong dipindah ke observasi terjauh dari centroid terdekatnya."""
    K = C.shape[0]
    counts = np.bincount(labels, minlength=K)
    empty = np.where(counts == 0)[0]
    if len(empty) == 0:
        return C, False
    C = C.copy()
    mind = d[np.arange(len(X)), labels].copy()
    for j in empty:
        i = int(np.argmax(mind))
        C[j] = X[i]
        mind[i] = -1.0
    return C, True


def decode_kmeans(X: np.ndarray, C: np.ndarray, counter: OFECounter | None = None):
    """Decoding Maulik & Bandyopadhyay (4.3)-(4.5) = 1 OFE (+1 OFE per repair).

    Returns (C_tilde, f, labels). C_tilde menggantikan kromosom/solusi (Lamarckian write-back).
    """
    while True:
        if counter is not None:
            counter.charge()
        d = sq_dist(X, C)
        labels = d.argmin(1)                                    # (4.3)
        C_rep, repaired = _repair_empty(X, C, labels, d)
        if repaired:                                            # evaluasi ulang setelah repair
            C = C_rep
            continue
        K, p = C.shape
        counts = np.bincount(labels, minlength=K).astype(float)
        sums = np.zeros((K, p))
        np.add.at(sums, labels, X)
        C_t = sums / counts[:, None]                            # (4.4)
        diff = X - C_t[labels]
        f = float((diff * diff).sum())                          # (4.5)
        if counter is not None:
            counter.record(f)
        return C_t, f, labels


# =============================================================================
# Keluarga K-Medoids
# =============================================================================
def medoid_cost(D: np.ndarray, medoids, counter: OFECounter | None = None):
    """J(M) = sum_i min_j d(x_i, m_j)   (4.2) = 1 OFE."""
    if counter is not None:
        counter.charge()
    sub = D[:, medoids]
    labels = sub.argmin(1)
    f = float(sub[np.arange(D.shape[0]), labels].sum())
    if counter is not None:
        counter.record(f)
    return f, labels


def assign_centroids(X, C):
    return sq_dist(X, C).argmin(1)


def assign_medoids(D, medoids):
    return D[:, medoids].argmin(1)
