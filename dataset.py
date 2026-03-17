from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from utils import Array, Bounds, ensure_2d


def synthetic_regression_function(x: Array) -> Array:
    """
    1D "true" function for regression (unknown to the learner).
    Chosen to be nonlinear + multimodal for a meaningful uncertainty story.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    peak1 = 1.0 * np.exp(-0.5 * ((x - 1.8) / 0.5) ** 2)
    peak2 = 0.8 * np.exp(-0.5 * ((x - 4.4) / 0.7) ** 2)
    wiggle = 0.20 * np.sin(3.0 * x) + 0.12 * np.cos(5.3 * x)
    trend = 0.05 * (x - 3.0)
    return peak1 + peak2 + wiggle + trend


@dataclass
class RegressionDataset:
    x_all: Array  # [N,1]
    y_all: Array  # [N]
    labeled_idx: List[int]
    pool_idx: List[int]

    def labeled(self) -> Tuple[Array, Array]:
        idx = np.array(self.labeled_idx, dtype=int)
        return self.x_all[idx], self.y_all[idx]

    def pool(self) -> Tuple[Array, Array]:
        idx = np.array(self.pool_idx, dtype=int)
        return self.x_all[idx], self.y_all[idx]

    def add_to_labeled(self, new_indices: List[int]) -> None:
        new_set = set(int(i) for i in new_indices)
        pool_set = set(self.pool_idx)
        selected = [i for i in self.pool_idx if i in new_set]
        if not selected:
            return
        self.labeled_idx.extend(selected)
        self.pool_idx = [i for i in self.pool_idx if i not in new_set]


def make_dataset(
    rng: np.random.Generator,
    bounds: Bounds,
    n_total: int = 200,
    noise_std: float = 0.08,
    n_initial_labeled: int = 8,
) -> RegressionDataset:
    x = rng.uniform(bounds.lo, bounds.hi, size=(int(n_total), 1))
    y_true = synthetic_regression_function(x)
    y = y_true + rng.normal(0.0, float(noise_std), size=y_true.shape)

    all_idx = list(range(int(n_total)))
    rng.shuffle(all_idx)
    labeled_idx = all_idx[: int(n_initial_labeled)]
    pool_idx = all_idx[int(n_initial_labeled) :]

    return RegressionDataset(x_all=ensure_2d(x), y_all=np.asarray(y, dtype=float).reshape(-1), labeled_idx=labeled_idx, pool_idx=pool_idx)


def make_test_grid(bounds: Bounds, n: int = 800) -> Tuple[Array, Array]:
    xg = bounds.linspace(n)
    yg = synthetic_regression_function(xg).reshape(-1)
    return xg, yg

