from itertools import product

import numpy as np
import pytest

from nextdoor import NextDoorForecaster
from nextdoor.inventory import (
    DemandDistribution,
    InventoryConfig,
    demand_from_forecaster,
    learn_inventory_policy,
    myopic_policy,
    replay_inventory,
    solve_inventory,
)


def constant(units):
    return DemandDistribution([units], [1.0])


def test_planning_ahead_reduces_peak_shortage():
    config = InventoryConfig(15, 5, 8, 1)
    laws = (constant(1), constant(9))
    exact, expected_cost = solve_inventory(config, laws)
    daily = myopic_policy(config, laws)

    assert exact[0, 0] == 5
    assert exact[1, 4] == 5
    assert expected_cost == pytest.approx(4)
    assert solve_inventory(config, laws, policy=daily)[1] == pytest.approx(32)
    costs, fill = replay_inventory(config, exact, [[1, 9]])
    np.testing.assert_array_equal(costs, [4])
    assert fill == 1
    costs, fill = replay_inventory(config, daily, [[1, 9]])
    np.testing.assert_array_equal(costs, [32])
    assert fill == pytest.approx(0.6)

    uncapped = InventoryConfig(15, 15, 8, 1)
    assert solve_inventory(uncapped, laws)[1] == 0
    assert solve_inventory(uncapped, laws, policy=myopic_policy(uncapped, laws))[1] == 0


def test_expected_cost_agrees_with_exhaustive_policy_search():
    config = InventoryConfig(2, 1, 5, 1)
    law = DemandDistribution([0, 3], [0.25, 0.75])
    laws = (law, law)
    paths = [[0, 0], [0, 3], [3, 0], [3, 3]]
    path_weights = np.array([1, 3, 3, 9]) / 16
    policies = [
        np.array([actions[:2] + (0,), actions[2:] + (0,)])
        for actions in product(range(2), repeat=4)
    ]

    for opening_stock in (0, 1, 2):
        policy, value = solve_inventory(config, laws, initial_stock=opening_stock)
        replay_cost, _ = replay_inventory(config, policy, paths, initial_stock=opening_stock)
        alternatives = [
            replay_inventory(config, candidate, paths, initial_stock=opening_stock)[0]
            @ path_weights
            for candidate in policies
        ]
        assert value == pytest.approx(min(alternatives))
        assert value == pytest.approx(replay_cost @ path_weights)


def test_myopic_and_exact_agree_on_final_day_and_respect_capacity():
    config = InventoryConfig(5, 2, 6, 1)
    laws = (DemandDistribution([1, 20], [0.7, 0.3]),)
    daily = myopic_policy(config, laws)
    exact, _ = solve_inventory(config, laws)
    np.testing.assert_array_equal(daily, [[2, 2, 2, 2, 1, 0]])
    np.testing.assert_array_equal(daily, exact)


def test_sampled_policy_is_reproducible_and_feasible():
    config = InventoryConfig(6, 3, 8, 1)
    laws = (DemandDistribution([1, 8], [0.95, 0.05]), constant(9))
    policy = learn_inventory_policy(config, laws, samples=17, seed=20)
    np.testing.assert_array_equal(policy, learn_inventory_policy(config, laws, samples=17, seed=20))
    assert np.all((policy >= 0) & (policy <= config.delivery_limit))
    assert np.all(policy + np.arange(config.capacity + 1) <= config.capacity)
    assert solve_inventory(config, laws, policy=policy)[1] >= solve_inventory(config, laws)[1]
    with pytest.raises(ValueError):
        learn_inventory_policy(config, laws, samples=0, seed=20)


def test_forecaster_adapter_uses_original_targets_and_weights():
    x = np.linspace(0, 1, 40).reshape(-1, 1)
    y = np.arange(1, len(x) + 1, dtype=float)
    forecaster = NextDoorForecaster(k_neighbours=5, target_transform="log1p", random_state=42)
    forecaster.train_nn(x, y)
    plan = x[[5, 18]]
    laws = demand_from_forecaster(forecaster, plan)
    assert len(laws) == len(plan)
    for row, law in zip(plan, laws, strict=True):
        explanation = forecaster.explain(row)
        np.testing.assert_array_equal(law.units, explanation.targets)
        np.testing.assert_allclose(law.weights, explanation.weights)


@pytest.mark.parametrize(
    ("units", "weights"),
    [
        ([], []),
        ([1, 2], [1]),
        ([-1], [1]),
        ([1.5], [1]),
        ([np.nan], [1]),
        ([1], [np.nan]),
        ([1, 2], [1.5, -0.5]),
        ([1], [0]),
    ],
)
def test_invalid_demand_is_rejected(units, weights):
    with pytest.raises(ValueError):
        DemandDistribution(units, weights)


@pytest.mark.parametrize(
    "args",
    [(-1, 2, 8, 1), (2, -1, 8, 1), (2, 2, -8, 1), (2, 2, 8, np.inf), (2, 1.5, 8, 1)],
)
def test_invalid_config_is_rejected(args):
    with pytest.raises(ValueError):
        InventoryConfig(*args)


def test_invalid_policy_and_replay_inputs_are_rejected():
    config = InventoryConfig(2, 1, 8, 1)
    laws = (constant(1),)
    policy, _ = solve_inventory(config, laws)
    with pytest.raises(ValueError):
        solve_inventory(config, laws, policy=[[0, 0, 1]])
    with pytest.raises(ValueError):
        solve_inventory(config, laws, initial_stock=3)
    with pytest.raises(ValueError):
        replay_inventory(config, policy, [[1, 2]])
    with pytest.raises(ValueError):
        replay_inventory(config, policy, [[-1]])
    with pytest.raises(ValueError):
        replay_inventory(config, policy, [[0.5]])


def test_zero_cost_component_uses_weighted_support_endpoints():
    law = DemandDistribution([0, 1, 4, 5], [0, 1, 3, 0])
    np.testing.assert_allclose(law.weights, [0, 0.25, 0.75, 0])

    free_holding = InventoryConfig(5, 5, 8, 0)
    assert myopic_policy(free_holding, (law,))[0, 0] == 4
    assert solve_inventory(free_holding, (law,))[1] == 0

    free_lost_sales = InventoryConfig(5, 5, 0, 1)
    assert solve_inventory(free_lost_sales, (law,))[1] == 0
    assert myopic_policy(free_lost_sales, (law,))[0, 0] <= 1


def test_zero_capacity_and_no_demand_fill_rate():
    config = InventoryConfig(0, 5, 8, 1)
    policy, value = solve_inventory(config, (constant(3),))
    np.testing.assert_array_equal(policy, [[0]])
    assert value == 24
    costs, fill = replay_inventory(config, policy, [[0], [0]])
    np.testing.assert_array_equal(costs, [0, 0])
    assert np.isnan(fill)
