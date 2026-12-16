"""Finite-horizon replenishment with immediate receipts and lost sales."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nextdoor.forecaster import NextDoorForecaster, _conformal_quantile


def _unit_counts(values: ArrayLike, name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if (
        array.dtype.kind not in "iuf"
        or not np.all(np.isfinite(array))
        or np.any(array < 0)
        or np.any(array >= 2**53)
        or (array.dtype.kind == "f" and np.any(array != np.floor(array)))
    ):
        raise ValueError(f"{name} must contain nonnegative integer unit counts below 2**53")
    return array.astype(np.int64)


def _integer(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


@dataclass(frozen=True)
class InventoryConfig:
    """Per-day order and shelf capacity, with linear per-unit penalties.

    Holding cost on the final day represents clearance cost. There is no
    additional terminal value.
    """

    capacity: int
    delivery_limit: int
    lost_sale_cost: float
    holding_cost: float

    def __post_init__(self) -> None:
        _integer(self.capacity, "capacity", 0, 2**62 - 1)
        _integer(self.delivery_limit, "delivery_limit", 0, 2**62 - 1)
        costs = (self.lost_sale_cost, self.holding_cost)
        if (
            any(
                isinstance(cost, bool)
                or not isinstance(cost, Real)
                or not np.isfinite(cost)
                or cost < 0
                for cost in costs
            )
            or not 0 < sum(map(float, costs)) < np.inf
        ):
            raise ValueError("Costs must be finite and nonnegative with a positive finite sum")


@dataclass(frozen=True, init=False)
class DemandDistribution:
    """One day's discrete demand law, with weights normalised to sum to one."""

    units: tuple[int, ...]
    weights: tuple[float, ...]

    def __init__(self, units: ArrayLike, weights: ArrayLike) -> None:
        counts = _unit_counts(units, "demand")
        probabilities = np.asarray(weights, dtype=float)
        if counts.ndim != 1 or counts.shape != probabilities.shape or counts.size == 0:
            raise ValueError("Demand and weights must be nonempty matching vectors")
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
            raise ValueError("Demand weights must be finite and nonnegative")
        if not np.any(probabilities > 0):
            raise ValueError("At least one demand weight must be positive")
        scaled = probabilities / probabilities.max()
        object.__setattr__(self, "units", tuple(map(int, counts)))
        object.__setattr__(self, "weights", tuple(map(float, scaled / scaled.sum())))

    def quantile(self, probability: float) -> int:
        """Return the smallest supported count with CDF at least probability."""
        if not 0 <= probability <= 1:
            raise ValueError("probability must be in [0, 1]")
        weights = np.asarray(self.weights)
        positive = weights > 0
        units = np.asarray(self.units)[positive]
        weights = weights[positive]
        order = np.argsort(units)
        cdf = np.cumsum(weights[order])
        position = np.searchsorted(cdf / cdf[-1], probability)
        return int(units[order[position]])


def demand_from_forecaster(
    model: NextDoorForecaster, plan: ArrayLike
) -> tuple[DemandDistribution, ...]:
    """Convert a fitted nextDoor model's neighbour targets into daily demand laws.

    Each row describes a day and must use features available at decision time.
    Train the forecaster on daily demand in integer units.
    """
    features = np.asarray(plan, dtype=float)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("plan must be a nonempty matrix with one row per day")
    return tuple(
        DemandDistribution(explanation.targets, explanation.weights)
        for explanation in (model.explain(row) for row in features)
    )


def _daily_bounds(
    laws: Sequence[DemandDistribution], alpha: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lower = np.array([law.quantile(alpha / 2) for law in laws], dtype=float)
    upper = np.array([law.quantile(1 - alpha / 2) for law in laws], dtype=float)
    return lower, upper


def campaign_interval(
    laws: Sequence[DemandDistribution],
    calibration_paths: ArrayLike,
    *,
    alpha: float = 0.1,
    calibration_laws: Sequence[Sequence[DemandDistribution]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simultaneous split-conformal demand bounds for one future campaign.

    Each row of calibration_paths is a complete held-out campaign in units.
    Supply its own frozen forecasts in calibration_laws for varying plans.
    Omit them only when every campaign has the same daily forecast laws.
    Under exchangeability of whole campaigns, the probability of covering
    all days together is at least 1 - alpha. Days may be dependent.
    An unsupported calibration rank gives [0, infinity] on every day.
    """
    if not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    paths = _unit_counts(calibration_paths, "calibration_paths")
    if paths.ndim != 2 or paths.size == 0 or paths.shape[1] != len(laws):
        raise ValueError("Expected a nonempty calibration matrix with one column per day")
    lower, upper = _daily_bounds(laws, alpha)
    if calibration_laws is None:
        cal_lower, cal_upper = lower, upper
    else:
        if len(calibration_laws) != len(paths) or any(
            len(plan) != len(laws) for plan in calibration_laws
        ):
            raise ValueError("Calibration forecasts must match the campaign and day counts")
        bounds = np.array([_daily_bounds(plan, alpha) for plan in calibration_laws])
        cal_lower, cal_upper = bounds[:, 0], bounds[:, 1]

    excess = np.maximum(cal_lower - paths, paths - cal_upper)
    scores = np.maximum(excess.max(axis=1), 0)
    correction = _conformal_quantile(scores, alpha)
    return np.maximum(0, lower - correction), upper + correction


def myopic_policy(config: InventoryConfig, laws: Sequence[DemandDistribution]) -> NDArray[np.int64]:
    """Order toward each day's newsvendor quantile, subject to both caps."""
    if len(laws) == 0:
        raise ValueError("At least one day of demand is required")
    stock = np.arange(config.capacity + 1, dtype=np.int64)
    if config.lost_sale_cost == 0:
        return np.zeros((len(laws), stock.size), dtype=np.int64)
    fractile = float(config.lost_sale_cost) / (
        float(config.lost_sale_cost) + float(config.holding_cost)
    )
    targets = np.array([law.quantile(fractile) for law in laws], dtype=np.int64)
    return np.clip(
        targets[:, None] - stock, 0, np.minimum(config.delivery_limit, config.capacity - stock)
    )


def _inventory_balance(
    supply: NDArray[np.int64], demand: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    balance = supply - demand
    return np.maximum(balance, 0), np.maximum(-balance, 0)


def _validate_policy(config: InventoryConfig, policy: ArrayLike, days: int) -> NDArray[np.int64]:
    actions = _unit_counts(policy, "policy")
    if actions.shape != (days, config.capacity + 1):
        raise ValueError("policy must have shape (days, capacity + 1)")
    stock = np.arange(config.capacity + 1, dtype=np.int64)
    if np.any(actions > np.minimum(config.delivery_limit, config.capacity - stock)):
        raise ValueError("policy contains infeasible orders")
    return actions


def _expected_cost_by_supply(
    config: InventoryConfig,
    law: DemandDistribution,
    stock: NDArray[np.int64],
    future: NDArray[np.float64],
) -> NDArray[np.float64]:
    leftover, lost = _inventory_balance(stock[:, None], np.asarray(law.units, dtype=np.int64))
    cost = float(config.lost_sale_cost) * lost + float(config.holding_cost) * leftover
    return (cost + future[leftover]) @ np.asarray(law.weights)


def solve_inventory(
    config: InventoryConfig,
    laws: Sequence[DemandDistribution],
    *,
    policy: ArrayLike | None = None,
    initial_stock: int = 0,
) -> tuple[NDArray[np.int64], float]:
    """Plan exactly by backward induction, or evaluate a supplied policy.

    Demand is exogenous and independent across days under the supplied laws.
    The table is indexed by day and opening stock. Returns expected total
    cost from initial_stock. Ties in the solver favour smaller orders.
    """
    if len(laws) == 0:
        raise ValueError("At least one day of demand is required")
    initial_stock = _integer(initial_stock, "initial_stock", 0, config.capacity)
    provided = None if policy is None else _validate_policy(config, policy, len(laws))
    stock = np.arange(config.capacity + 1, dtype=np.int64)
    if provided is None:
        orders = np.arange(min(config.delivery_limit, config.capacity) + 1, dtype=np.int64)
        supply = stock[:, None] + orders
        feasible = supply <= config.capacity
        safe_supply = np.minimum(supply, config.capacity)
    future = np.zeros(stock.size)
    rows = []
    for day in reversed(range(len(laws))):
        expected = _expected_cost_by_supply(config, laws[day], stock, future)
        if provided is None:
            action = np.where(feasible, expected[safe_supply], np.inf).argmin(axis=1)
        else:
            action = provided[day]
        rows.append(action)
        future = expected[stock + action]
    return np.stack(rows[::-1]), float(future[initial_stock])


def learn_inventory_policy(
    config: InventoryConfig,
    laws: Sequence[DemandDistribution],
    *,
    samples: int,
    seed: int | None = None,
) -> NDArray[np.int64]:
    """Fit tabular Q values by simulated Bellman backups, working backwards.

    For each day, reuse the same independent demand draws across actions.
    The empirical distribution represents the sample average of the Q
    targets for every state and action. Aggregate draws by neighbour index
    to keep the backup no larger than the original demand law.
    """
    samples = _integer(samples, "samples", 1, np.iinfo(np.intp).max)
    rng = np.random.default_rng(seed)
    empirical_laws = []
    for law in laws:
        indices = rng.choice(len(law.units), size=samples, p=law.weights)
        frequencies = np.bincount(indices, minlength=len(law.units))
        empirical_laws.append(DemandDistribution(law.units, frequencies))
    return solve_inventory(config, empirical_laws)[0]


def replay_inventory(
    config: InventoryConfig,
    policy: ArrayLike,
    paths: ArrayLike,
    *,
    initial_stock: int = 0,
) -> tuple[NDArray[np.float64], float]:
    """Score a frozen policy on latent demand paths shaped (episodes, days).

    Returns per-episode costs and aggregate unit fill rate. Fill rate is NaN
    when every path has zero demand.
    """
    demand = _unit_counts(paths, "paths")
    if demand.ndim != 2 or demand.size == 0:
        raise ValueError("paths must be a nonempty (episodes, days) matrix")
    initial_stock = _integer(initial_stock, "initial_stock", 0, config.capacity)
    actions = _validate_policy(config, policy, demand.shape[1])
    stock = np.full(demand.shape[0], initial_stock, dtype=np.int64)
    costs = np.zeros(stock.size)
    lost_units = 0.0
    for daily_actions, daily_demand in zip(actions, demand.T, strict=True):
        stock, lost = _inventory_balance(stock + daily_actions[stock], daily_demand)
        costs = costs + float(config.lost_sale_cost) * lost + float(config.holding_cost) * stock
        lost_units += lost.sum(dtype=float)
    total_demand = demand.sum(dtype=float)
    return costs, float(1 - lost_units / total_demand) if total_demand else float("nan")
