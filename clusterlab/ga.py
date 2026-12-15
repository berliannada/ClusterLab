"""Genetic Algorithm untuk clustering: GA-K-Means dan GA-K-Medoids (5.1, 5.3, 5.6).

Aturan budget (5.1, 12.4):
- populasi awal dievaluasi N OFE; elite tidak dievaluasi ulang (fitness cache);
- setiap generasi mengevaluasi N - E offspring;
- run berhenti tepat ketika penghitung OFE = budget (generasi terakhir boleh parsial);
- stagnation stop hanya bila `stagnation` diisi (mode interaktif, 12.5).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import config
from .init import kmeanspp, kmedoidspp, pam_build, random_centroids, random_medoids
from .objective import BudgetExhausted, OFECounter, decode_kmeans, medoid_cost, sq_dist
from .results import RunResult


def _params(overrides: dict | None) -> dict:
    p = dict(config.GA_DEFAULTS)
    if overrides:
        p.update({k: v for k, v in overrides.items() if k in p})
    return p


def _tournament(fit: np.ndarray, size: int, rng: np.random.Generator) -> int:
    """Tournament selection (minimisasi), dengan pengembalian."""
    idx = rng.integers(len(fit), size=size)
    return int(idx[np.argmin(fit[idx])])


def n_elite(pop_size: int, elite_frac: float) -> int:
    return int(round(elite_frac * pop_size))


def generations_for_budget(budget: int, pop_size: int, elite_frac: float = 0.10):
    """G = floor((B - N)/(N - E)) dan sisa OFE untuk generasi parsial (5.2)."""
    E = n_elite(pop_size, elite_frac)
    G = (budget - pop_size) // (pop_size - E)
    rest = (budget - pop_size) - G * (pop_size - E)
    return G, rest


# =============================================================================
# GA-K-Means
# =============================================================================
def _crossover_centroids(C1, C2, rng):
    """Arithmetic crossover setelah pencocokan Hungarian (5.11)."""
    cost = np.sqrt(sq_dist(C1, C2))            # ||c_j^(1) - c_k^(2)||
    _, perm = linear_sum_assignment(cost)       # pi*: centroid j induk 1 <-> perm[j] induk 2
    lam = rng.random()
    return lam * C1 + (1 - lam) * C2[perm]


def _mutate_centroids(C, p_m, sigma, rng):
    """Mutasi Gaussian per koordinat dengan peluang p_m (5.1)."""
    mask = rng.random(C.shape) < p_m
    if mask.any():
        C = C.copy()
        C[mask] += rng.normal(0.0, sigma, size=mask.sum())
    return C


def ga_kmeans(X: np.ndarray, K: int, seed: int = 0, params: dict | None = None,
              budget: int = config.BUDGET_OFE, callback=None) -> RunResult:
    p = _params(params)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    cnt = OFECounter(budget, callback=callback)
    N, E = int(p["pop_size"]), n_elite(int(p["pop_size"]), p["elite_frac"])
    best = dict(f=np.inf, C=None, labels=None)
    pop, fit = [], []
    gen, stop, since_improve = 0, "budget", 0

    def evaluate(C):
        Ct, f, lab = decode_kmeans(X, C, cnt)       # Lamarckian write-back
        if f < best["f"]:
            best.update(f=f, C=Ct, labels=lab)
        return Ct, f

    try:
        n_inf = int(round(p["informed_frac"] * N))  # Hybrid Initialization 70:30 (5.3)
        for i in range(N):
            C0 = kmeanspp(X, K, rng) if i < n_inf else random_centroids(X, K, rng)
            Ct, f = evaluate(C0)
            pop.append(Ct); fit.append(f)
        fit = np.array(fit)
        while gen < p["max_generations"]:
            best_before = best["f"]
            order = np.argsort(fit)
            new_pop = [pop[i] for i in order[:E]]
            new_fit = list(fit[order[:E]])           # fitness cache untuk elite
            for _ in range(N - E):
                a = _tournament(fit, p["tournament_size"], rng)
                b = _tournament(fit, p["tournament_size"], rng)
                if rng.random() < p["p_crossover"]:
                    child = _crossover_centroids(pop[a], pop[b], rng)
                else:
                    child = (pop[a] if rng.random() < 0.5 else pop[b]).copy()
                child = _mutate_centroids(child, p["p_mutation"], p["sigma"], rng)
                Ct, f = evaluate(child)
                new_pop.append(Ct); new_fit.append(f)
            pop, fit = new_pop, np.array(new_fit)
            gen += 1
            if best["f"] < best_before - 1e-12:
                since_improve = 0
            else:
                since_improve += 1
            if p["stagnation"] and since_improve >= p["stagnation"]:
                stop = "stagnasi"
                break
    except BudgetExhausted:
        stop = "budget"
    return RunResult("GA-K-Means", best["f"], best["labels"], best["C"], cnt.used, gen,
                     time.perf_counter() - t0, stop, curve=cnt.curve_sampled(), info=dict(params=p))


# =============================================================================
# GA-K-Medoids
# =============================================================================
def _crossover_medoids(M1, M2, K, rng):
    """Set-based crossover berbasis irisan (5.6 langkah 1-4): anak selalu K indeks unik."""
    s1, s2 = set(M1.tolist()), set(M2.tolist())
    inter = list(s1 & s2)
    sym = list(s1 ^ s2)
    need = K - len(inter)
    extra = list(rng.choice(sym, size=need, replace=False)) if need > 0 else []
    return np.array(inter + extra, dtype=int)


def neighbor_radius_q(n: int, K: int, rho: float) -> int:
    """q = max(1, ceil(rho (n - K)))   (5.12)."""
    return max(1, int(np.ceil(rho * (n - K))))


def replace_one_medoid(D, M, rho, rng):
    """Ganti satu medoid acak m_j dengan observasi acak dari Q_rho(m_j) (5.12), r = 1."""
    n, K = D.shape[0], len(M)
    j = int(rng.integers(K))
    q = neighbor_radius_q(n, K, rho)
    d = D[:, M[j]].astype(float).copy()
    d[M] = np.inf                               # hanya non-medoid
    if q >= n - K:
        cand = np.where(np.isfinite(d))[0]
    else:
        cand = np.argpartition(d, q - 1)[:q]    # q non-medoid terdekat
    M2 = M.copy()
    M2[j] = int(rng.choice(cand))
    return M2


def ga_kmedoids(D: np.ndarray, K: int, seed: int = 0, params: dict | None = None,
                budget: int = config.BUDGET_OFE, callback=None) -> RunResult:
    p = _params(params)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n = D.shape[0]
    cnt = OFECounter(budget, callback=callback)
    N, E = int(p["pop_size"]), n_elite(int(p["pop_size"]), p["elite_frac"])
    best = dict(f=np.inf, M=None, labels=None)
    pop, fit = [], []
    gen, stop, since_improve = 0, "budget", 0

    def evaluate(M):
        f, lab = medoid_cost(D, M, cnt)
        if f < best["f"]:
            best.update(f=f, M=M.copy(), labels=lab)
        return f

    try:
        n_inf = int(round(p["informed_frac"] * N))
        for i in range(N):
            if i == 0:
                M0 = pam_build(D, K)                 # satu kandidat PAM BUILD (5.3)
            elif i < n_inf:
                M0 = kmedoidspp(D, K, rng)           # medoid-aware seeding stokastik
            else:
                M0 = random_medoids(n, K, rng)
            pop.append(M0); fit.append(evaluate(M0))
        fit = np.array(fit)
        while gen < p["max_generations"]:
            best_before = best["f"]
            order = np.argsort(fit)
            new_pop = [pop[i] for i in order[:E]]
            new_fit = list(fit[order[:E]])
            for _ in range(N - E):
                a = _tournament(fit, p["tournament_size"], rng)
                b = _tournament(fit, p["tournament_size"], rng)
                if rng.random() < p["p_crossover"]:
                    child = _crossover_medoids(pop[a], pop[b], K, rng)
                else:
                    child = (pop[a] if rng.random() < 0.5 else pop[b]).copy()
                if rng.random() < p["p_mutation"]:   # p_m per individu
                    child = replace_one_medoid(D, child, p["rho"], rng)
                new_pop.append(child); new_fit.append(evaluate(child))
            pop, fit = new_pop, np.array(new_fit)
            gen += 1
            if best["f"] < best_before - 1e-12:
                since_improve = 0
            else:
                since_improve += 1
            if p["stagnation"] and since_improve >= p["stagnation"]:
                stop = "stagnasi"
                break
    except BudgetExhausted:
        stop = "budget"
    return RunResult("GA-K-Medoids", best["f"], best["labels"], best["M"], cnt.used, gen,
                     time.perf_counter() - t0, stop, curve=cnt.curve_sampled(), info=dict(params=p))
