"""Uji unit inti ClusterLab (13.1: objektif, decoding, operator, repair, OFE counter, reproducibility).

Jalankan dari folder proyek:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from clusterlab import config, data, experiment
from clusterlab.ga import _crossover_medoids, generations_for_budget, neighbor_radius_q, replace_one_medoid
from clusterlab.objective import OFECounter, decode_kmeans, sse
from clusterlab.sa import schedule


@pytest.fixture(scope="module")
def iris():
    return data.prepare_dataset("D4")


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "a": rng.normal(size=80), "b": rng.exponential(size=80),
        "c": rng.integers(0, 3, 80), "d": rng.choice(["x", "y"], 80),
    })
    types = {"a": "kontinu", "b": "kontinu", "c": "ordinal", "d": "nominal"}
    roles = {k: "fitur" for k in types}
    return data.preprocess(df, types, roles, name="campuran", code="MIX")


def test_decoding_tidak_menaikkan_sse(iris):
    rng = np.random.default_rng(1)
    for _ in range(20):
        C = iris.X[rng.choice(iris.n, 3, replace=False)] + rng.normal(0, 0.3, (3, iris.p))
        Ct, f, _ = decode_kmeans(iris.X, C)
        assert f <= sse(iris.X, C) + 1e-9          # J(C~) <= J(C)


def test_repair_cluster_kosong_menambah_ofe(iris):
    C = np.vstack([iris.X.mean(0), iris.X.mean(0) + 100])      # centroid kedua jauh -> kosong
    cnt = OFECounter(10)
    Ct, f, lab = decode_kmeans(iris.X, C, cnt)
    assert cnt.used == 2 and len(np.unique(lab)) == 2


@pytest.mark.parametrize("method", config.METAHEURISTICS)
def test_ofe_tepat_budget(iris, method):
    r, rec = experiment.run_method(method, iris, 3, seed=7)
    assert r.ofe == config.BUDGET_OFE and r.stop_reason == "budget"


@pytest.mark.parametrize("method", config.METAHEURISTICS)
def test_reproducible(iris, method):
    a, _ = experiment.run_method(method, iris, 3, seed=3)
    b, _ = experiment.run_method(method, iris, 3, seed=3)
    assert a.objective == b.objective and np.array_equal(a.labels, b.labels)


def test_stagnasi_hanya_bila_diaktifkan(iris):
    r, _ = experiment.run_method("SA-K-Means", iris, 3, seed=1, params=dict(stagnation=200))
    assert r.stop_reason == "stagnasi" and r.ofe < config.BUDGET_OFE


def test_medoid_unik_setelah_operator():
    rng = np.random.default_rng(0)
    D = rng.random((60, 60)); D = (D + D.T) / 2; np.fill_diagonal(D, 0)
    M1, M2 = np.array([1, 2, 3, 4]), np.array([3, 4, 10, 11])
    for _ in range(200):
        c = _crossover_medoids(M1, M2, 4, rng)
        assert len(set(c.tolist())) == 4
        m = replace_one_medoid(D, c, 0.2, rng)
        assert len(set(m.tolist())) == 4


def test_rumus_budget():
    assert generations_for_budget(5000, 50) == (110, 0)
    assert generations_for_budget(5000, 20) == (276, 12)
    assert generations_for_budget(5000, 100) == (54, 40)
    L, a = schedule(1.0, 5000, 105, 50, 1e-3)
    assert L == 97 and abs(a - 0.9306) < 1e-4
    assert neighbor_radius_q(569, 2, 0.05) == 29 and neighbor_radius_q(569, 2, 0.20) == 114


def test_skenario(mixed, iris):
    assert iris.scenario.code == "S1"
    assert mixed.scenario.code == "S3" and mixed.distance == "gower"
    D = mixed.D
    assert D.shape == (80, 80) and np.allclose(D, D.T) and D.min() >= 0 and D.max() <= 1


def test_metode_campuran_berjalan(mixed):
    for m in config.KMEDOIDS_FAMILY:
        r, rec = experiment.run_method(m, mixed, 2, seed=1)
        assert np.isfinite(rec["silhouette"]) and np.isnan(rec["dbi"])
    with pytest.raises(ValueError):
        experiment.run_method("K-Means", mixed, 2, seed=1)
