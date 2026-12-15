"""Ringkasan statistik dan uji hipotesis (7.4).

- Baseline vs GA vs SA (per dataset, per keluarga): Kruskal-Wallis, lanjut Dunn dengan koreksi Holm.
- GA vs SA (pertanyaan utama): Wilcoxon rank-sum (Mann-Whitney) dua sisi + Vargha-Delaney A12.
- Hit rate: uji eksak Fisher.
- Koreksi Holm lintas dataset untuk uji GA vs SA (kolom p_holm).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats as st

from . import config
from .metrics import a12


def holm(pvals) -> np.ndarray:
    """Koreksi Holm-Bonferroni."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan per dataset x metode: mean, SD, median, min, max objective + metrik lain (7.4)."""
    r = runs[runs["context"] == "eksperimen"]
    agg = r.groupby(["dataset", "family", "method"]).agg(
        n_run=("objective", "size"),
        obj_mean=("objective", "mean"), obj_sd=("objective", "std"), obj_median=("objective", "median"),
        obj_min=("objective", "min"), obj_max=("objective", "max"),
        gap_mean=("gap", "mean"), gap_median=("gap", "median"), hit_rate=("hit", "mean"),
        silhouette=("silhouette", "mean"), dbi=("dbi", "mean"), chi=("chi", "mean"),
        ari=("ari", "mean"), nmi=("nmi", "mean"),
        ofe_mean=("ofe", "mean"), runtime_mean=("runtime", "mean"),
    )
    if "ofe_to_gap1" in r.columns:
        agg["ofe_to_gap1_median"] = r.groupby(["dataset", "family", "method"])["ofe_to_gap1"].median()
    return agg.reset_index()


def dunn_test(groups: dict) -> pd.DataFrame:
    """Uji Dunn (dengan koreksi ties) untuk semua pasangan kelompok; p disesuaikan Holm."""
    names = list(groups)
    allv = np.concatenate([np.asarray(groups[g], float) for g in names])
    ranks = st.rankdata(allv)
    N = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12.0 * (N - 1)) if N > 1 else 0.0
    mean_rank, sizes, pos = {}, {}, 0
    for g in names:
        k = len(groups[g])
        mean_rank[g] = ranks[pos:pos + k].mean()
        sizes[g] = k
        pos += k
    rows = []
    for a, b in itertools.combinations(names, 2):
        se = np.sqrt((N * (N + 1) / 12.0 - tie) * (1 / sizes[a] + 1 / sizes[b]))
        z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else 0.0
        rows.append(dict(group_1=a, group_2=b, z=z, p=2 * st.norm.sf(abs(z))))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"])
    return out


def family_tests(runs: pd.DataFrame):
    """Kruskal-Wallis + Dunn per dataset dan keluarga (baseline vs GA vs SA)."""
    r = runs[runs["context"] == "eksperimen"]
    kw_rows, dunn_rows = [], []
    for (ds, fam), g in r.groupby(["dataset", "family"]):
        groups = {m: gg["objective"].to_numpy() for m, gg in g.groupby("method")}
        if len(groups) < 2:
            continue
        vals = list(groups.values())
        if np.ptp(np.concatenate(vals)) == 0:
            H, p = 0.0, 1.0
        else:
            H, p = st.kruskal(*vals)
        kw_rows.append(dict(dataset=ds, family=fam, H=H, p=p))
        d = dunn_test(groups)
        d.insert(0, "family", fam); d.insert(0, "dataset", ds)
        dunn_rows.append(d)
    kw = pd.DataFrame(kw_rows)
    dunn = pd.concat(dunn_rows, ignore_index=True) if dunn_rows else pd.DataFrame()
    return kw, dunn


def ga_vs_sa(runs: pd.DataFrame) -> pd.DataFrame:
    """GA vs SA per dataset dan keluarga: Mann-Whitney dua sisi, A12, Fisher hit rate, Holm lintas dataset."""
    r = runs[runs["context"] == "eksperimen"]
    rows = []
    pairs = {"kmeans": ("GA-K-Means", "SA-K-Means"), "kmedoids": ("GA-K-Medoids", "SA-K-Medoids")}
    for (ds, fam), g in r.groupby(["dataset", "family"]):
        ga_m, sa_m = pairs[fam]
        x = g.loc[g["method"] == ga_m, "objective"].to_numpy()
        y = g.loc[g["method"] == sa_m, "objective"].to_numpy()
        if len(x) == 0 or len(y) == 0:
            continue
        if np.ptp(np.concatenate([x, y])) == 0:
            U, p = len(x) * len(y) / 2, 1.0
        else:
            U, p = st.mannwhitneyu(x, y, alternative="two-sided")
        hx = int(g.loc[g["method"] == ga_m, "hit"].sum())
        hy = int(g.loc[g["method"] == sa_m, "hit"].sum())
        _, p_f = st.fisher_exact([[hx, len(x) - hx], [hy, len(y) - hy]])
        A = a12(x, y)
        rows.append(dict(dataset=ds, family=fam, GA=ga_m, SA=sa_m, median_GA=np.median(x), median_SA=np.median(y),
                         U=U, p=p, A12=A, interpretasi=_a12_label(A), HR_GA=hx / len(x), HR_SA=hy / len(y),
                         p_fisher_HR=p_f))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"])
    return out


def _a12_label(A: float) -> str:
    """Besaran efek A12 (Vargha & Delaney, 2000): |A-0,5| < 0,06 dapat diabaikan, < 0,14 kecil, < 0,21 sedang."""
    d = abs(A - 0.5)
    size = "dapat diabaikan" if d < 0.06 else "kecil" if d < 0.14 else "sedang" if d < 0.21 else "besar"
    arah = "GA lebih baik" if A > 0.5 else "SA lebih baik" if A < 0.5 else "seimbang"
    return f"{arah} ({size})" if size != "dapat diabaikan" else "tidak ada kecenderungan berarti"


def sensitivity_summary(sruns: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan sensitivity per metode x faktor x level, dengan Kruskal-Wallis antarlevel."""
    agg = sruns.groupby(["method", "factor", "level"]).agg(
        is_default=("is_default", "first"), n_run=("objective", "size"),
        obj_mean=("objective", "mean"), obj_sd=("objective", "std"), obj_median=("objective", "median"),
        gap_mean=("gap", "mean"), silhouette=("silhouette", "mean"), runtime_mean=("runtime", "mean"),
    ).reset_index()
    kw = []
    for (m, f), g in sruns.groupby(["method", "factor"]):
        vals = [gg["objective"].to_numpy() for _, gg in g.groupby("level")]
        if np.ptp(np.concatenate(vals)) == 0:
            p = 1.0
        else:
            p = st.kruskal(*vals).pvalue
        kw.append(dict(method=m, factor=f, p_kruskal=p))
    return agg.merge(pd.DataFrame(kw), on=["method", "factor"])
