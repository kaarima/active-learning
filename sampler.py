from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import numpy as np

from utils import Array


@dataclass(frozen=True)
class SamplingConfig:
    batch_size: int = 1
    strategy: Literal["uncertainty", "random"] = "uncertainty"


def select_most_uncertain(pool_idx: List[int], pool_std: Array, k: int) -> List[int]:
    """
    Select indices (into the dataset's global index space) corresponding to
    the largest predictive std in the pool.
    """
    k = int(k)
    if k <= 0 or not pool_idx:
        return []
    std = np.asarray(pool_std, dtype=float).reshape(-1)
    order = np.argsort(-std)  # descending
    chosen = [pool_idx[int(i)] for i in order[: min(k, len(pool_idx))]]
    return chosen


def select_random(pool_idx: List[int], rng: np.random.Generator, k: int) -> List[int]:
    k = int(k)
    if k <= 0 or not pool_idx:
        return []
    k = min(k, len(pool_idx))
    chosen = rng.choice(np.array(pool_idx, dtype=int), size=k, replace=False)
    return [int(i) for i in chosen.tolist()]

