"""Konfigurasi default ClusterLab (Rancangan Revisi 5).

Seluruh nilai default di sini mengikuti tabel "Default GA" (5.1), "Default SA" (5.2),
Adaptive Step (5.5), level sensitivitas (8.1-8.2), dan batas unggahan (3.7).
Nomor persamaan pada komentar merujuk ke dokumen rancangan.
"""
from __future__ import annotations

# ----------------------------------------------------------------------------- budget
BUDGET_OFE = 5000            # budget OFE per run GA/SA (7.2, 12.4)
N_REPS_MAIN = 30             # repetisi eksperimen utama (7.2)
N_REPS_SENS = 10             # repetisi per level sensitivity (8)
K_RANGE = tuple(range(2, 11))  # rentang K untuk prosedur 6.3

# ----------------------------------------------------------------------------- metode
KMEANS_FAMILY = ("K-Means", "GA-K-Means", "SA-K-Means")
KMEDOIDS_FAMILY = ("PAM", "GA-K-Medoids", "SA-K-Medoids")
ALL_METHODS = KMEANS_FAMILY + KMEDOIDS_FAMILY
METAHEURISTICS = ("GA-K-Means", "SA-K-Means", "GA-K-Medoids", "SA-K-Medoids")


def family_of(method: str) -> str:
    """Keluarga metode: 'kmeans' (centroid) atau 'kmedoids' (medoid)."""
    return "kmeans" if method in KMEANS_FAMILY else "kmedoids"


# ----------------------------------------------------------------------------- Default GA (5.1)
GA_DEFAULTS = dict(
    pop_size=50,          # N
    elite_frac=0.10,      # E = round(0,1 N)
    tournament_size=3,
    p_crossover=0.80,     # p_c
    p_mutation=0.10,      # p_m: per koordinat (K-Means), per individu (K-Medoids)
    sigma=0.10,           # mutation strength GA-K-Means (5.1)
    rho=0.20,             # radius tetangga GA-K-Medoids (5.12), r = 1
    informed_frac=0.70,   # Hybrid Initialization (5.3)
    max_generations=1000, # batas pengaman, tidak mengikat
    stagnation=None,      # None = mati (eksperimen); 20 generasi pada mode interaktif
)

# ----------------------------------------------------------------------------- Default SA (5.2, 5.5)
SA_DEFAULTS = dict(
    chi0=0.80,            # initial acceptance (5.4)
    n_calibration=100,    # tetangga acak untuk kalibrasi T0
    tmin_ratio=1e-3,      # T_min = 10^-3 T0 (5.5)
    L_T=50,               # iterasi per level suhu
    step_multiplier=1.0,  # m pada Adaptive Step (5.5)
    s0=0.10,              # skala awal s0 = 0,10 x m
    gamma=1.25,           # faktor penyesuaian
    acc_low=0.20,         # target acceptance bawah
    acc_high=0.40,        # target acceptance atas
    s_min=0.005,          # batas bawah s (x m)
    s_max=1.0,            # batas atas s (x m)
    rho=0.20,             # radius tetangga SA-K-Medoids (5.12)
    pool_informed=3,      # pool awal (5.3): 3 informed + 2 random
    pool_random=2,
    stagnation=None,      # None = mati (eksperimen); 2000 iterasi pada mode interaktif
)

INTERACTIVE_STAGNATION = dict(ga=20, sa=2000)   # 12.5

# ----------------------------------------------------------------------------- sensitivity (8.1-8.2)
# Kolom tengah setiap tuple adalah nilai default.
SENSITIVITY_LEVELS = {
    "GA-K-Means": {
        "pop_size": (20, 50, 100),
        "p_crossover": (0.60, 0.80, 0.95),
        "p_mutation": (0.01, 0.10, 0.20),
        "sigma": (0.05, 0.10, 0.20),
    },
    "GA-K-Medoids": {
        "pop_size": (20, 50, 100),
        "p_crossover": (0.60, 0.80, 0.95),
        "p_mutation": (0.01, 0.10, 0.20),
        "rho": (0.05, 0.20, 1.00),
    },
    "SA-K-Means": {
        "chi0": (0.50, 0.80, 0.95),
        "L_T": (25, 50, 100),
        "step_multiplier": (0.5, 1.0, 2.0),
    },
    "SA-K-Medoids": {
        "chi0": (0.50, 0.80, 0.95),
        "L_T": (25, 50, 100),
        "rho": (0.05, 0.20, 1.00),
    },
}

PARAM_LABELS = {
    "pop_size": "Population size N",
    "p_crossover": "Crossover probability p_c",
    "p_mutation": "Mutation probability p_m",
    "sigma": "Mutation strength sigma",
    "rho": "Radius tetangga rho",
    "chi0": "Initial acceptance chi0",
    "L_T": "Iterations per temperature L_T",
    "step_multiplier": "Adaptive step multiplier m",
}

# ----------------------------------------------------------------------------- batas unggahan (3.7)
LIMITS = {
    # nama: (batas NORMAL atas, batas WARNING atas); di atas WARNING = BLOCKED
    "p": (10, 30),
    "n": (2000, 5000),
    "file_mb": (5, 10),
    "K": (10, 15),
}
ORDINAL_UNIQUE_MAX = 7       # diskrit dengan u_v <= 7 diperlakukan ordinal (3.4)
SKEW_SUGGEST_LOG1P = 2.0     # saran log1p bila min >= 0 dan skewness > 2 (3.3 langkah 8)

# ----------------------------------------------------------------------------- metrik evaluasi
HIT_RATE_GAP = 0.1           # Gap <= 0,1 % (7.2)
CONV_GAP = 1.0               # OFE untuk mencapai Gap <= 1 % (7.4)
CURVE_STEP = 10              # resolusi penyimpanan kurva konvergensi (OFE)
