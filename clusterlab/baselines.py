"""Baseline K-Means (Lloyd) dan PAM (BUILD + SWAP) dengan pencatatan OFE (7.2 langkah 4-5).

OFE baseline dicatat apa adanya sebagai pembanding biaya:
- K-Means: satu iterasi Lloyd (assignment + update) = 1 OFE.
- PAM: evaluasi solusi awal = 1 OFE; satu iterasi SWAP lengkap (menilai semua pasangan
  medoid/non-medoid lalu melakukan pertukaran terbaik) = 1 OFE.
"""
from __future__ import annotations

import time

import numpy as np

from . import config
from .init import kmeanspp, kmedoidspp, pam_build
from .objective import OFECounter, decode_kmeans, medoid_cost
from .results import RunResult

_BIG = 10 ** 7


def kmeans(X: np.ndarray, K: int, seed: int = 0, n_init: int = 1, max_iter: int = 300, tol: float = 1e-10,
           callback=None) -> RunResult:
    """K-Means Lloyd dengan inisialisasi K-Means++; n_init=1 pada eksperimen utama."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best = None
    total_ofe, total_it = 0, 0
    curves = []
    for _ in range(n_init):
        cnt = OFECounter(_BIG, callback=callback)
        C = kmeanspp(X, K, rng)
        prev = np.inf
        it = 0
        while it < max_iter:
            C, f, labels = decode_kmeans(X, C, cnt)
            it += 1
            if np.isfinite(prev) and prev - f <= tol * max(1.0, abs(prev)):
                break
            prev = f
        total_ofe += cnt.used
        total_it += it
        curves.append(cnt.curve_sampled(1))
        if best is None or f < best[1]:
            best = (C, f, labels)
    C, f, labels = best
    curve = np.minimum.accumulate(np.concatenate(curves))
    return RunResult("K-Means", f, labels, C, total_ofe, total_it, time.perf_counter() - t0, "konvergen",
                     curve=curve, info=dict(n_init=n_init, curve_unit="iterasi"))



def _swap_once(
    D: np.ndarray,
    med: np.ndarray,
    chunk: int = 512,
    counter: OFECounter | None = None,
):
    """Cari SWAP terbaik; setiap kandidat pertukaran dihitung sebagai 1 OFE."""
    n = D.shape[0]
    K = len(med)

    sub = D[:, med].astype(float)
    order = np.argsort(sub, axis=1)

    nearest = sub[np.arange(n), order[:, 0]]
    second = sub[np.arange(n), order[:, 1]] if K > 1 else np.full(n, np.inf)

    cur = nearest.sum()
    best_delta, best_pair = 0.0, None

    is_med = np.zeros(n, dtype=bool)
    is_med[med] = True
    cand = np.where(~is_med)[0]

    for j in range(K):
        dwo = np.where(order[:, 0] == j, second, nearest)

        for s in range(0, len(cand), chunk):
            hs = cand[s:s + chunk]

            cost = np.minimum(
                D[:, hs].astype(float),
                dwo[:, None]
            ).sum(axis=0)

            # Setiap kandidat pertukaran dihitung sebagai 1 OFE
            if counter is not None:
                for value in cost:
                    counter.charge()
                    counter.record(float(value))

            k = int(np.argmin(cost))
            delta = cost[k] - cur

            if delta < best_delta - 1e-12:
                best_delta = delta
                best_pair = (j, int(hs[k]))

    return best_delta, best_pair




def pam(
    D: np.ndarray,
    K: int,
    seed: int = 0,
    init: str = "k-medoids++",
    max_iter: int = 100,
    callback=None,
) -> RunResult:
    """PAM dengan satu OFE untuk setiap evaluasi kandidat solusi."""

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n = D.shape[0]

    # Batas maksimum OFE:
    # 1 evaluasi solusi awal + seluruh kandidat swap setiap iterasi
    pam_budget = 1 + max_iter * K * (n - K)

    cnt = OFECounter(pam_budget, callback=callback)

    med = pam_build(D, K) if init == "build" else kmedoidspp(D, K, rng)

    # Evaluasi solusi awal = 1 OFE
    f, labels = medoid_cost(D, med, cnt)

    it = 0
    stop_reason = "max_iter"

    while it < max_iter:

        # Setiap kandidat swap dihitung sebagai 1 OFE
        delta, pair = _swap_once(D, med, counter=cnt)

        it += 1

        if pair is None:
            stop_reason = "konvergen"
            break

        med = med.copy()
        med[pair[0]] = pair[1]

        # Hitung ulang objective solusi terpilih secara eksak.
        # Tidak menambah OFE karena kandidat sudah dievaluasi di _swap_once().
        f, labels = medoid_cost(D, med)

       

    return RunResult(
        "PAM",
        f,
        labels,
        med,
        cnt.used,
        it,
        time.perf_counter() - t0,
        stop_reason,
        curve=cnt.curve_sampled(1),
        info=dict(
            init=init,
            curve_unit="OFE",
            ofe_definition="one_candidate_swap",
        ),
    )

