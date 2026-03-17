from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from utils import Array, ensure_2d


@dataclass
class GPRegressorConfig:
    nu: float = 2.5
    length_scale: float = 0.8
    signal_variance: float = 1.0
    noise_variance: float = 1e-5
    normalize_y: bool = True
    n_restarts_optimizer: int = 4
    random_state: int = 0


class GPRegressor:
    """
    Simple GP regression model exposing predictive mean and uncertainty (std).
    """

    def __init__(self, cfg: GPRegressorConfig) -> None:
        self.cfg = cfg
        kernel = (
            ConstantKernel(self.cfg.signal_variance, (1e-3, 1e3))
            * Matern(length_scale=self.cfg.length_scale, nu=self.cfg.nu)
            + WhiteKernel(noise_level=self.cfg.noise_variance, noise_level_bounds=(1e-10, 1e-1))
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=self.cfg.normalize_y,
            n_restarts_optimizer=self.cfg.n_restarts_optimizer,
            random_state=self.cfg.random_state,
        )
        self._fit = False

    def fit(self, x: Array, y: Array) -> None:
        x2 = ensure_2d(x)
        y1 = np.asarray(y, dtype=float).reshape(-1)
        self.gp.fit(x2, y1)
        self._fit = True

    def predict(self, x: Array) -> Tuple[Array, Array]:
        if not self._fit:
            raise RuntimeError("Model must be fit before predict().")
        x2 = ensure_2d(x)
        mu, std = self.gp.predict(x2, return_std=True)
        return mu.reshape(-1), std.reshape(-1)

    @property
    def kernel_(self):
        return self.gp.kernel_

