"""Simulated Annealing untuk clustering: SA-K-Means dan SA-K-Medoids (5.2, 5.3, 5.5, 5.6).

Jadwal (5.4)-(5.8):
    T0   = -mean(dE+) / ln(chi0)            dari 100 tetangga acak solusi awal
    Tmin = 1e-3 T0
    L    = floor((B - B_init) / L_T),        B_init = 5 (pool) + 100 (kalibrasi)
    alpha= (Tmin/T0)^(1/(L-1))
    T(t) = T0 alpha^l(t),  l(t) = min(floor((t - B_init)/L_T), L-1),  t = OFE terpakai
Sisa OFE setelah L level dijalankan pada T_min sehingga run berakhir tepat pada budget.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import config
from .ga import replace_one_medoid
from .init import kmeanspp, kmedoidspp, pam_build, random_centroids, random_medoids
from .objective import BudgetExhausted, OFECounter, decode_kmeans, medoid_cost
from .results import RunResult


def _params(overrides: dict | None) -> dict:
    p = dict(config.SA_DEFAULTS)
    if overrides:
        p.update({k: v for k, v in overrides.items() if k in p})
    return p


def schedule(T0: float, budget: int, b_init: int, L_T: int, tmin_ratio: float):
    """L dan alpha dari budget (5.6)-(5.7)."""
    L = max(1, (budget - b_init) // L_T)
    alpha = (tmin_ratio) ** (1.0 / (L - 1)) if L > 1 else 1.0
    return L, alpha


def calibrate_T0(deltas: list, chi0: float, f0: float) -> float:
    """T0 = -mean(dE+)/ln(chi0)   (5.4). Cadangan bila tidak ada tetangga yang memburuk."""
    pos = [d for d in deltas if d > 0]
    if pos:
        return -float(np.mean(pos)) / math.log(chi0)
    nz = [abs(d) for d in deltas if d != 0]
    base = float(np.mean(nz)) if nz else max(abs(f0), 1.0) * 1e-3
    return -base / math.log(chi0)


def _metropolis(dE: float, T: float, rng) -> bool:
    """P(terima) = 1 bila dE <= 0, exp(-dE/T) bila dE > 0   (5.3)."""
    if dE <= 0:
        return True
    if T <= 0:
        return False
    return rng.random() < math.exp(-dE / T)


# =============================================================================
# SA-K-Means
# =============================================================================
def sa_kmeans(X: np.ndarray, K: int, seed: int = 0, params: dict | None = None,
              budget: int = config.BUDGET_OFE, callback=None) -> RunResult:
    p = _params(params)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    cnt = OFECounter(budget, callback=callback)
    m = p["step_multiplier"]
    s = p["s0"] * m
    s_lo, s_hi = p["s_min"] * m, p["s_max"] * m
    best = dict(f=np.inf, C=None, labels=None)
    it, stop, since_improve = 0, "budget", 0
    T0 = L = alpha = None
    step_hist = []

    def evaluate(C):
        Ct, f, lab = decode_kmeans(X, C, cnt)
        if f < best["f"]:
            best.update(f=f, C=Ct, labels=lab)
        return Ct, f

    def neighbor(C, step):
        """Pilih satu centroid acak lalu geser seluruh koordinatnya: c_j' = c_j + N(0, s^2 I)   (5.9)."""
        Cn = C.copy()
        j = rng.integers(C.shape[0])
        Cn[j] = Cn[j] + rng.normal(0.0, step, size=C.shape[1])
        return Cn

    try:
        # pool awal 3 informed + 2 random (5.3)
        pool = [kmeanspp(X, K, rng) for _ in range(p["pool_informed"])] + \
               [random_centroids(X, K, rng) for _ in range(p["pool_random"])]
        evals = [evaluate(C) for C in pool]
        cur, fcur = min(evals, key=lambda e: e[1])
        # kalibrasi T0 dari tetangga acak solusi awal (5.4)
        deltas = []
        for _ in range(p["n_calibration"]):
            _, fn = evaluate(neighbor(cur, s))
            deltas.append(fn - fcur)
        b_init = cnt.used
        T0 = calibrate_T0(deltas, p["chi0"], fcur)
        L, alpha = schedule(T0, budget, b_init, p["L_T"], p["tmin_ratio"])
        level, acc, att = 0, 0, 0
        while True:
            ell = min((cnt.used - b_init) // p["L_T"], L - 1)      # (5.8)
            if ell != level:                                      # akhir level: Adaptive Step (5.10)
                a = acc / att if att else 0.0
                if a > p["acc_high"]:
                    s = min(p["gamma"] * s, s_hi)
                elif a < p["acc_low"]:
                    s = max(s / p["gamma"], s_lo)
                step_hist.append((level, a, s))
                level, acc, att = ell, 0, 0
            T = T0 * alpha ** ell
            best_before = best["f"]
            Cn, fn = evaluate(neighbor(cur, s))
            att += 1
            it += 1
            if _metropolis(fn - fcur, T, rng):
                cur, fcur = Cn, fn
                acc += 1
            if best["f"] < best_before - 1e-12:
                since_improve = 0
            else:
                since_improve += 1
            if p["stagnation"] and since_improve >= p["stagnation"]:
                stop = "stagnasi"
                break
    except BudgetExhausted:
        stop = "budget"
    return RunResult("SA-K-Means", best["f"], best["labels"], best["C"], cnt.used, it,
                     time.perf_counter() - t0, stop, curve=cnt.curve_sampled(),
                     info=dict(params=p, T0=T0, L=L, alpha=alpha, step_hist=step_hist))


# =============================================================================
# SA-K-Medoids
# =============================================================================
def sa_kmedoids(D: np.ndarray, K: int, seed: int = 0, params: dict | None = None,
                budget: int = config.BUDGET_OFE, callback=None) -> RunResult:
    p = _params(params)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n = D.shape[0]
    cnt = OFECounter(budget, callback=callback)
    best = dict(f=np.inf, M=None, labels=None)
    it, stop, since_improve = 0, "budget", 0
    T0 = L = alpha = None

    def evaluate(M):
        f, lab = medoid_cost(D, M, cnt)
        if f < best["f"]:
            best.update(f=f, M=M.copy(), labels=lab)
        return f

    try:
        # pool: 3 informed (satu dari PAM BUILD) + 2 random (5.3, 5.7)
        pool = [pam_build(D, K)] + [kmedoidspp(D, K, rng) for _ in range(p["pool_informed"] - 1)] + \
               [random_medoids(n, K, rng) for _ in range(p["pool_random"])]
        fs = [evaluate(M) for M in pool]
        i0 = int(np.argmin(fs))
        cur, fcur = pool[i0], fs[i0]
        deltas = [evaluate(replace_one_medoid(D, cur, p["rho"], rng)) - fcur for _ in range(p["n_calibration"])]
        b_init = cnt.used
        T0 = calibrate_T0(deltas, p["chi0"], fcur)
        L, alpha = schedule(T0, budget, b_init, p["L_T"], p["tmin_ratio"])
        while True:
            ell = min((cnt.used - b_init) // p["L_T"], L - 1)
            T = T0 * alpha ** ell
            best_before = best["f"]
            Mn = replace_one_medoid(D, cur, p["rho"], rng)
            fn = evaluate(Mn)
            it += 1
            if _metropolis(fn - fcur, T, rng):
                cur, fcur = Mn, fn
            if best["f"] < best_before - 1e-12:
                since_improve = 0
            else:
                since_improve += 1
            if p["stagnation"] and since_improve >= p["stagnation"]:
                stop = "stagnasi"
                break
    except BudgetExhausted:
        stop = "budget"
    return RunResult("SA-K-Medoids", best["f"], best["labels"], best["M"], cnt.used, it,
                     time.perf_counter() - t0, stop, curve=cnt.curve_sampled(),
                     info=dict(params=p, T0=T0, L=L, alpha=alpha))
