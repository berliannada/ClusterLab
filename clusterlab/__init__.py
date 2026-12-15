"""ClusterLab: Metaheuristic Clustering Optimization Studio.

Paket inti untuk membandingkan K-Means, PAM, GA-K-Means, SA-K-Means, GA-K-Medoids,
dan SA-K-Medoids sesuai Rancangan Aplikasi & Desain Eksperimen Revisi 5.
"""
from . import config, data, objective, init, baselines, ga, sa, metrics, kselect, experiment, stats  # noqa: F401
from .experiment import run_method  # noqa: F401

__version__ = "1.0.0"
