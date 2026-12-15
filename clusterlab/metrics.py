"""Metrik evaluasi (7.3): Silhouette, DBI, CHI, ARI, NMI, gap, hit rate."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)

from . import config


def internal_metrics(labels: np.ndarray, X: np.ndarray | None = None, D: np.ndarray | None = None,
                     distance: str = "euclidean") -> dict:
    """Silhouette, DBI, CHI. Pada jalur Gower hanya Silhouette (berbasis matriks jarak) yang dihitung."""
    out = dict(silhouette=np.nan, dbi=np.nan, chi=np.nan)
    k = len(np.unique(labels))
    if k < 2 or k >= len(labels):
        return out
    if distance == "gower":
        out["silhouette"] = float(silhouette_score(D, labels, metric="precomputed"))
        return out
    out["silhouette"] = float(silhouette_score(X, labels))
    out["dbi"] = float(davies_bouldin_score(X, labels))
    out["chi"] = float(calinski_harabasz_score(X, labels))
    return out


def external_metrics(labels: np.ndarray, y: np.ndarray | None) -> dict:
    """ARI dan NMI terhadap label referensi; hanya dipakai pada pengecekan akhir."""
    if y is None:
        return dict(ari=np.nan, nmi=np.nan)
    return dict(ari=float(adjusted_rand_score(y, labels)), nmi=float(normalized_mutual_info_score(y, labels)))


def gap_percent(J: np.ndarray, J_star: float) -> np.ndarray:
    """Gap_r (%) = 100 (J_r - J*) / J*   (7.1)."""
    return 100.0 * (np.asarray(J, float) - J_star) / J_star


def hit_rate(gaps: np.ndarray, thr: float = config.HIT_RATE_GAP) -> float:
    """HR = (1/R) sum I(Gap_r <= 0,1 %)   (7.2)."""
    gaps = np.asarray(gaps, float)
    return float(np.mean(gaps <= thr + 1e-12))


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney A12 (7.3): peluang objective x lebih kecil daripada y (seri = 0,5)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    less = (x[:, None] < y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((less + 0.5 * eq) / (len(x) * len(y)))


def ofe_to_gap(curve: np.ndarray, J_star: float, thr: float = config.CONV_GAP, step: int = config.CURVE_STEP):
    """OFE pertama ketika best-so-far mencapai Gap <= thr (resolusi `step` OFE); NaN bila tidak tercapai."""
    if curve is None or len(curve) == 0:
        return np.nan
    g = gap_percent(curve, J_star)
    hit = np.where(g <= thr + 1e-12)[0]
    return float((hit[0] + 1) * step) if len(hit) else np.nan
