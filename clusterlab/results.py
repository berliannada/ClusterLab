"""Struktur hasil satu run."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunResult:
    method: str
    objective: float                 # SSE (keluarga K-Means) atau total distance (K-Medoids)
    labels: np.ndarray
    solution: np.ndarray             # centroid (K x p) atau indeks medoid (K,)
    ofe: int                         # OFE terpakai (termasuk OFE repair)
    iterations: int                  # generasi (GA), iterasi (SA/Lloyd/SWAP)
    runtime: float                   # detik
    stop_reason: str                 # 'budget', 'stagnasi', 'konvergen', 'dihentikan'
    curve: np.ndarray = field(repr=False, default=None)   # best-so-far per CURVE_STEP OFE
    info: dict = field(default_factory=dict)
