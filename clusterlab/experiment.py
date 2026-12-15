"""Pelaksana eksperimen: run tunggal, eksperimen utama (7.2), sensitivity OFAT (8).

Setiap run menghasilkan satu baris catatan (Experiment Log, 12.3) dan satu kurva konvergensi.
Eksperimen utama dan sensitivity selalu memakai stagnation=None (12.5).
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

from . import config
from .baselines import kmeans, pam
from .ga import ga_kmeans, ga_kmedoids
from .metrics import external_metrics, gap_percent, hit_rate, internal_metrics, ofe_to_gap
from .sa import sa_kmeans, sa_kmedoids


def run_method(method: str, data, K: int, seed: int, params: dict | None = None,
               budget: int = config.BUDGET_OFE, context: str = "eksperimen", callback=None,
               baseline_variant: str | None = None):
    """Jalankan satu metode pada PreparedData. Mengembalikan (RunResult, record dict)."""
    if method not in data.scenario.methods:
        raise ValueError(f"{method} tidak tersedia pada skenario {data.scenario.code}.")
    params = dict(params or {})
    if method == "K-Means":
        n_init = 10 if baseline_variant == "n_init10" else 1
        res = kmeans(data.X, K, seed=seed, n_init=n_init, callback=callback)
    elif method == "PAM":
        init = "build" if baseline_variant == "build" else "k-medoids++"
        res = pam(data.distance_matrix(), K, seed=seed, init=init, callback=callback)
    elif method == "GA-K-Means":
        res = ga_kmeans(data.X, K, seed=seed, params=params, budget=budget, callback=callback)
    elif method == "SA-K-Means":
        res = sa_kmeans(data.X, K, seed=seed, params=params, budget=budget, callback=callback)
    elif method == "GA-K-Medoids":
        res = ga_kmedoids(data.distance_matrix(), K, seed=seed, params=params, budget=budget, callback=callback)
    elif method == "SA-K-Medoids":
        res = sa_kmedoids(data.distance_matrix(), K, seed=seed, params=params, budget=budget, callback=callback)
    else:
        raise KeyError(method)

    t_metric = time.perf_counter()
    im = internal_metrics(res.labels, X=data.X, D=data.D, distance=data.distance)
    em = external_metrics(res.labels, data.y)          # label dibuka hanya untuk evaluasi akhir
    sizes = np.bincount(res.labels, minlength=K)
    used_params = res.info.get("params", {})
    rec = dict(
        run_id=uuid.uuid4().hex[:10],
        timestamp=datetime.now().isoformat(timespec="seconds"),
        context=context,
        dataset=data.code or data.name,
        dataset_name=data.name,
        scenario=data.scenario.code,
        distance=data.distance,
        n=data.n, p=data.p, K=K,
        method=method + (f" ({baseline_variant})" if baseline_variant else ""),
        family=config.family_of(method),
        seed=seed,
        budget=budget if method in config.METAHEURISTICS else np.nan,
        objective=res.objective,
        ofe=res.ofe,
        iterations=res.iterations,
        runtime=res.runtime,
        metric_time=time.perf_counter() - t_metric,
        stop_reason=res.stop_reason,
        min_cluster_size=int(sizes.min()),
        small_cluster_warning=bool(sizes.min() < max(2, 0.02 * data.n)),
        params=json.dumps({k: used_params[k] for k in sorted(used_params)}, default=float) if used_params else "{}",
        T0=res.info.get("T0", np.nan),
        **im, **em,
    )
    return res, rec


def _job(method, data, K, seed, params, budget, context, baseline_variant=None, tag=None):
    res, rec = run_method(method, data, K, seed, params, budget, context, baseline_variant=baseline_variant)
    if tag:
        rec.update(tag)
    return rec, res.curve.astype(np.float32), res.labels.astype(np.int16)


def _parallel(jobs, n_jobs, progress=None):
    if n_jobs == 1:
        out = []
        for i, j in enumerate(jobs):
            out.append(_job(*j[0], **j[1]))
            if progress:
                progress(i + 1, len(jobs))
        return out
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, verbose=5)(delayed(_job)(*a, **kw) for a, kw in jobs)


# =============================================================================
# Eksperimen utama (7.2)
# =============================================================================
def main_jobs(datasets: dict, Ks: dict, reps: int = config.N_REPS_MAIN, budget: int = config.BUDGET_OFE,
              methods=None):
    jobs = []
    for code, data in datasets.items():
        for method in data.scenario.methods:
            if methods and method not in methods:
                continue
            for r in range(1, reps + 1):
                jobs.append(((method, data, Ks[code], r, None, budget, "eksperimen"), {}))
    return jobs


def run_main_experiment(datasets: dict, Ks: dict, reps: int = config.N_REPS_MAIN,
                        budget: int = config.BUDGET_OFE, n_jobs: int = 1, methods=None, progress=None):
    """6 metode x dataset numerik + 3 metode x dataset campuran, `reps` repetisi, seed r = 1..reps."""
    jobs = main_jobs(datasets, Ks, reps, budget, methods)
    # referensi praktik: K-Means n_init=10 dan PAM BUILD deterministik, sekali per dataset
    for code, data in datasets.items():
        if "K-Means" in data.scenario.methods:
            jobs.append((("K-Means", data, Ks[code], 0, None, budget, "referensi"), dict(baseline_variant="n_init10")))
        if "PAM" in data.scenario.methods:
            jobs.append((("PAM", data, Ks[code], 0, None, budget, "referensi"), dict(baseline_variant="build")))
    out = _parallel(jobs, n_jobs, progress)
    runs = pd.DataFrame([o[0] for o in out])
    curves = {o[0]["run_id"]: o[1] for o in out}
    labels = {o[0]["run_id"]: o[2] for o in out}
    runs = add_gap(runs, curves)
    return runs, curves, labels


def add_gap(runs: pd.DataFrame, curves: dict | None = None) -> pd.DataFrame:
    """Gap (7.1) dan hit (Gap <= 0,1 %) terhadap J* per dataset dan keluarga metode."""
    runs = runs.copy()
    key = ["dataset", "family", "K"]
    runs["J_star"] = runs.groupby(key)["objective"].transform("min")
    runs["gap"] = 100.0 * (runs["objective"] - runs["J_star"]) / runs["J_star"]   # (7.1)
    runs["hit"] = runs["gap"] <= config.HIT_RATE_GAP + 1e-12
    if curves is not None:
        conv = []
        for rid, js, meth in zip(runs["run_id"], runs["J_star"], runs["method"]):
            if meth.split(" ")[0] in config.METAHEURISTICS and rid in curves:
                conv.append(ofe_to_gap(curves[rid], js))
            else:
                conv.append(np.nan)
        runs["ofe_to_gap1"] = conv
    return runs


# =============================================================================
# Sensitivity OFAT (8)
# =============================================================================
def sensitivity_jobs(data, K: int, reps: int = config.N_REPS_SENS, budget: int = config.BUDGET_OFE,
                     levels: dict | None = None, methods=None):
    levels = levels or config.SENSITIVITY_LEVELS
    jobs = []
    for method, factors in levels.items():
        if methods and method not in methods:
            continue
        if method not in data.scenario.methods:
            continue
        defaults = config.GA_DEFAULTS if method.startswith("GA") else config.SA_DEFAULTS
        for factor, vals in factors.items():
            for v in vals:
                tag = dict(factor=factor, level=v, is_default=bool(defaults[factor] == v))
                for r in range(1, reps + 1):
                    jobs.append(((method, data, K, r, {factor: v}, budget, "sensitivity"), dict(tag=tag)))
    return jobs


def run_sensitivity(data, K: int, reps: int = config.N_REPS_SENS, budget: int = config.BUDGET_OFE,
                    levels: dict | None = None, n_jobs: int = 1, methods=None, progress=None):
    jobs = sensitivity_jobs(data, K, reps, budget, levels, methods)
    out = _parallel(jobs, n_jobs, progress)
    runs = pd.DataFrame([o[0] for o in out])
    curves = {o[0]["run_id"]: o[1] for o in out}
    runs["J_star"] = runs.groupby(["family"])["objective"].transform("min")
    runs["gap"] = 100.0 * (runs["objective"] - runs["J_star"]) / runs["J_star"]
    return runs, curves


# =============================================================================
# Simpan / muat hasil (dipakai aplikasi Streamlit)
# =============================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def save_results(runs: pd.DataFrame, curves: dict, prefix: str, folder: str = RESULTS_DIR):
    os.makedirs(folder, exist_ok=True)
    runs.to_csv(os.path.join(folder, f"{prefix}_runs.csv"), index=False)
    np.savez_compressed(os.path.join(folder, f"{prefix}_curves.npz"), **curves)


def load_results(prefix: str, folder: str = RESULTS_DIR):
    f = os.path.join(folder, f"{prefix}_runs.csv")
    if not os.path.exists(f):
        return None, None
    runs = pd.read_csv(f)
    c = os.path.join(folder, f"{prefix}_curves.npz")
    curves = dict(np.load(c)) if os.path.exists(c) else {}
    return runs, curves
