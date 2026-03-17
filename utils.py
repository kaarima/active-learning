from __future__ import annotations

from dataclasses import dataclass
from math import erf
from typing import Tuple

import numpy as np


Array = np.ndarray


def set_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def ensure_2d(x: Array) -> Array:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def mse(y_true: Array, y_pred: Array) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def standard_normal_cdf(z: Array) -> Array:
    z = np.asarray(z, dtype=float)
    v_erf = np.vectorize(erf)
    return 0.5 * (1.0 + v_erf(z / np.sqrt(2.0)))


def standard_normal_pdf(z: Array) -> Array:
    z = np.asarray(z, dtype=float)
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * (z**2))


@dataclass(frozen=True)
class Bounds:
    lo: float = 0.0
    hi: float = 6.0

    def linspace(self, n: int) -> Array:
        return np.linspace(self.lo, self.hi, int(n)).reshape(-1, 1)

