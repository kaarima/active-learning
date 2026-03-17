from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from dataset import RegressionDataset, make_dataset, make_test_grid
from model import GPRegressor, GPRegressorConfig
from sampler import SamplingConfig, select_most_uncertain, select_random
from utils import Bounds, Array, mse, set_seed


@dataclass
class RunResult:
    mses: List[float]
    labeled_counts: List[int]
    final_mu: Array
    final_std: Array
    final_x_l: Array
    final_y_l: Array


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Active Learning for Small-Data Regression (GP uncertainty sampling)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-total", type=int, default=200)
    p.add_argument("--init-labeled", type=int, default=8)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--noise-std", type=float, default=0.08)
    p.add_argument("--save", default="", help="Optional prefix to save plots (e.g., outputs/al)")
    return p.parse_args()


def run_loop(
    dataset: RegressionDataset,
    rng: np.random.Generator,
    bounds: Bounds,
    iters: int,
    sampling: SamplingConfig,
) -> RunResult:
    x_test, y_test = make_test_grid(bounds=bounds, n=900)

    model = GPRegressor(GPRegressorConfig(random_state=0))

    mses: List[float] = []
    labeled_counts: List[int] = []

    for _ in range(int(iters) + 1):
        x_l, y_l = dataset.labeled()
        model.fit(x_l, y_l)
        mu_t, std_t = model.predict(x_test)

        mses.append(mse(y_test, mu_t))
        labeled_counts.append(int(len(dataset.labeled_idx)))

        # Stop if no more pool points.
        if not dataset.pool_idx:
            break

        # Choose next sample(s) from pool.
        x_p, _y_p = dataset.pool()
        mu_p, std_p = model.predict(x_p)

        if sampling.strategy == "random":
            chosen = select_random(dataset.pool_idx, rng=rng, k=sampling.batch_size)
        else:
            chosen = select_most_uncertain(dataset.pool_idx, pool_std=std_p, k=sampling.batch_size)

        dataset.add_to_labeled(chosen)

    # Final model for plotting.
    x_l, y_l = dataset.labeled()
    model.fit(x_l, y_l)
    final_mu, final_std = model.predict(x_test)
    return RunResult(
        mses=mses,
        labeled_counts=labeled_counts,
        final_mu=final_mu,
        final_std=final_std,
        final_x_l=x_l,
        final_y_l=y_l,
    )


def plot_results(
    bounds: Bounds,
    x_test: Array,
    y_test: Array,
    active: RunResult,
    random_res: RunResult,
    save_prefix: str = "",
) -> None:
    # 1) Learning curve
    fig1, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.plot(active.mses, marker="o", label="Active (highest uncertainty)")
    ax1.plot(random_res.mses, marker="o", label="Random sampling")
    ax1.set_title("Active learning improves data-efficiency (MSE vs iterations)")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("MSE on test grid")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()

    # 2) Final surrogate (active vs random)
    fig2, axes = plt.subplots(1, 2, figsize=(14.0, 4.6), sharey=True)
    for ax, res, title in [
        (axes[0], active, "Final model (Active sampling)"),
        (axes[1], random_res, "Final model (Random sampling)"),
    ]:
        ax.plot(x_test.reshape(-1), y_test.reshape(-1), color="#222222", linewidth=2.0, label="True function")
        ax.plot(x_test.reshape(-1), res.final_mu.reshape(-1), color="#1f77b4", linewidth=2.0, label="GP mean")
        ax.fill_between(
            x_test.reshape(-1),
            (res.final_mu - 2 * res.final_std).reshape(-1),
            (res.final_mu + 2 * res.final_std).reshape(-1),
            color="#1f77b4",
            alpha=0.18,
            label="Uncertainty (±2σ)",
        )
        ax.scatter(res.final_x_l.reshape(-1), res.final_y_l.reshape(-1), color="#d62728", s=30, zorder=4, label="Labeled points")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("y")
    axes[0].legend(loc="best", fontsize=9)
    fig2.tight_layout()

    if save_prefix:
        from pathlib import Path

        out = Path(save_prefix)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig1.savefig(out.with_name(out.name + "_learning_curve.png"), dpi=160)
        fig2.savefig(out.with_name(out.name + "_final_models.png"), dpi=160)

    plt.show()


def main() -> None:
    args = parse_args()
    rng = set_seed(args.seed)
    bounds = Bounds(0.0, 6.0)

    # Create one base dataset and clone indices so both strategies start identical.
    base = make_dataset(
        rng=rng,
        bounds=bounds,
        n_total=args.n_total,
        noise_std=args.noise_std,
        n_initial_labeled=args.init_labeled,
    )

    active_ds = RegressionDataset(
        x_all=base.x_all.copy(),
        y_all=base.y_all.copy(),
        labeled_idx=list(base.labeled_idx),
        pool_idx=list(base.pool_idx),
    )
    random_ds = RegressionDataset(
        x_all=base.x_all.copy(),
        y_all=base.y_all.copy(),
        labeled_idx=list(base.labeled_idx),
        pool_idx=list(base.pool_idx),
    )

    active = run_loop(
        dataset=active_ds,
        rng=rng,
        bounds=bounds,
        iters=args.iters,
        sampling=SamplingConfig(batch_size=args.batch, strategy="uncertainty"),
    )

    random_res = run_loop(
        dataset=random_ds,
        rng=rng,
        bounds=bounds,
        iters=args.iters,
        sampling=SamplingConfig(batch_size=args.batch, strategy="random"),
    )

    x_test, y_test = make_test_grid(bounds=bounds, n=900)
    plot_results(bounds, x_test, y_test, active=active, random_res=random_res, save_prefix=args.save)


if __name__ == "__main__":
    main()

