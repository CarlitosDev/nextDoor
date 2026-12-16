"""Compare daily ordering, exact planning and sampled Q on synthetic demand.

Run from the repository root with `uv run python benchmarks/inventory_control.py`.
Each policy receives the same unseen demand paths for paired evaluation.
"""

from __future__ import annotations

import argparse

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nextdoor import NextDoorForecaster
from nextdoor.inventory import (
    InventoryConfig,
    campaign_interval,
    demand_from_forecaster,
    learn_inventory_policy,
    myopic_policy,
    replay_inventory,
    solve_inventory,
)


def _features(day: ArrayLike, promotion: ArrayLike) -> NDArray[np.float64]:
    angle = 2 * np.pi * np.asarray(day) / 7
    return np.column_stack((np.sin(angle), np.cos(angle), promotion))


def _demand_rate(features: NDArray[np.float64]) -> NDArray[np.float64]:
    return 2.0 + 0.5 * features[:, 0] + 7 * features[:, 2]


def _fit_forecaster(seed: int) -> NextDoorForecaster:
    rng = np.random.default_rng(seed)
    days = np.arange(280)
    features = _features(days, rng.binomial(1, 0.3, len(days)))
    demand = rng.poisson(_demand_rate(features))
    model = NextDoorForecaster(k_neighbours=15, random_state=seed, target_transform="log1p")
    model.train_nn(features, demand.astype(float))
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=15, help="Maximum shelf stock")
    parser.add_argument("--delivery-limit", type=int, default=5, help="Daily delivery cap")
    parser.add_argument("--samples", type=int, default=512, help="Sampled Q draws per day")
    parser.add_argument("--paths", type=int, default=10_000, help="Unseen evaluation paths")
    parser.add_argument("--calibration-paths", type=int, default=500, help="Held-out campaigns")
    parser.add_argument("--alpha", type=float, default=0.1, help="Campaign miscoverage probability")
    parser.add_argument("--fit-seed", type=int, default=42)
    parser.add_argument("--learning-seed", type=int, default=23)
    parser.add_argument("--test-seed", type=int, default=91)
    args = parser.parse_args(argv)
    if not 0 < args.alpha < 1 or args.calibration_paths < 1:
        parser.error("Require 0 < alpha < 1 and at least one calibration path")
    if args.paths < 2:
        parser.error("--paths must be at least 2 for the paired interval")
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not 0 <= args.fit_seed < 2**32 or min(args.learning_seed, args.test_seed) < 0:
        parser.error("seeds must be nonnegative and --fit-seed must be below 2**32")
    try:
        config = InventoryConfig(args.capacity, args.delivery_limit, 8, 1)
    except ValueError as exc:
        parser.error(str(exc))

    model = _fit_forecaster(args.fit_seed)
    plan = _features(np.arange(7), [0, 0, 1, 1, 0, 0, 0])
    laws = demand_from_forecaster(model, plan)
    # A child stream keeps calibration independent of the original evaluation draws.
    cal_rng = np.random.default_rng(np.random.SeedSequence(args.test_seed).spawn(1)[0])
    calibration = cal_rng.poisson(_demand_rate(plan), size=(args.calibration_paths, len(plan)))
    lower, upper = campaign_interval(laws, calibration, alpha=args.alpha)
    daily = myopic_policy(config, laws)
    learned = learn_inventory_policy(config, laws, samples=args.samples, seed=args.learning_seed)
    optimal, optimum = solve_inventory(config, laws)

    rng = np.random.default_rng(args.test_seed)
    paths = rng.poisson(_demand_rate(plan), size=(args.paths, len(plan)))
    reference, _ = replay_inventory(config, daily, paths)

    print(f"{args.paths:,} synthetic campaigns, cap {args.delivery_limit} units/day")
    print(
        f"{1 - args.alpha:.1%} simultaneous demand band ({len(calibration)} calibration campaigns)"
    )
    print("Day   Promo    Mean   Lower   Upper")
    for day, mean in enumerate(model.predict(plan)):
        promo = "yes" if plan[day, 2] else "no"
        print(f"{day + 1:3}   {promo:>5} {mean:7.2f} {lower[day]:7.0f} {upper[day]:7.0f}")
    covered = (paths >= lower) & (paths <= upper)
    print(f"Whole-campaign coverage: {covered.all(axis=1).mean():.2%}")
    print(f"Mean daily width: {(upper - lower).mean():.2f} units")
    print(
        f"{'Policy':<16} {'Fitted cost':>11} {'Fitted gap':>10} {'Test cost':>10} "
        f"{'Fill':>8} {'Paired saving (95% CI)':>27}"
    )
    policies = (("Daily quantile", daily), ("Sampled Q", learned), ("Exact planning", optimal))
    for name, policy in policies:
        _, fitted_cost = solve_inventory(config, laws, policy=policy)
        costs, fill = replay_inventory(config, policy, paths)
        savings = reference - costs
        mean_saving = float(savings.mean())
        radius = 1.96 * float(savings.std(ddof=1)) / np.sqrt(args.paths)
        interval = f"[{mean_saving - radius:.3f}, {mean_saving + radius:.3f}]"
        print(
            f"{name:<16} {fitted_cost:11.3f} {fitted_cost - optimum:10.3f} "
            f"{costs.mean():10.3f} {fill:8.2%} {mean_saving:10.3f} {interval:>16}"
        )


if __name__ == "__main__":
    main()
