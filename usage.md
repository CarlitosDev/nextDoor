# Usage guide

## Plan inventory across a promotion

This standalone example covers a two-day promotion with demand of one unit
today and nine tomorrow. The store starts empty and can receive up to five
units per day. Receipts arrive before demand, unsold units carry forward,
and unmet demand is lost. The holding cost on the last day represents
clearance cost.

```python
from nextdoor.inventory import (
    DemandDistribution,
    InventoryConfig,
    learn_inventory_policy,
    myopic_policy,
    replay_inventory,
    solve_inventory,
)

config = InventoryConfig(
    capacity=15, delivery_limit=5, lost_sale_cost=8, holding_cost=1
)
laws = (DemandDistribution([1], [1]), DemandDistribution([9], [1]))
opening_stock = 0

daily = myopic_policy(config, laws)
exact, expected_cost = solve_inventory(config, laws, initial_stock=opening_stock)
sampled = learn_inventory_policy(config, laws, samples=32, seed=42)

for name, policy in (("daily quantile", daily), ("exact", exact), ("sampled Q", sampled)):
    costs, fill = replay_inventory(config, policy, [[1, 9]], initial_stock=opening_stock)
    print(name, int(policy[0, opening_stock]), float(costs[0]), fill)
```

Each line shows the policy name, first-day order, total penalty, and unit
fill rate. The daily rule orders one unit on day one, costs £32, and fills
60% of demand. Both planning policies order five, cost £4, and fill 100%.

| API | Inputs and outputs |
|---|---|
| `DemandDistribution(units, weights)` | Takes nonnegative integer demand counts and matching nonnegative weights. Weights are normalised. |
| `demand_from_forecaster(model, plan)` | Takes a fitted `NextDoorForecaster` and a feature matrix with one row per day. Returns daily demand distributions from the neighbours' original targets and weights. |
| `myopic_policy(config, laws)` | Returns orders based on each day's cost-weighted demand quantile. |
| `solve_inventory(config, laws, initial_stock=0, policy=None)` | Returns the policy table and its expected total cost from the given opening stock. Supply a policy to evaluate it under the same demand model. |
| `learn_inventory_policy(config, laws, samples=..., seed=...)` | Returns a policy from sampled daily demand and backward Bellman updates. `samples` is the number of draws per day. |
| `replay_inventory(config, policy, paths, initial_stock=0)` | Takes demand paths shaped `(episodes, days)`. Returns one cost per episode and the share of total demand served. Fill rate is `NaN` when total demand is zero. |

Read an order as `policy[day, opening_stock]`, with day indexed from zero.
For a stochastic comparison, replay every policy on the same held-out paths
and use the same opening stock. Expected cost and replayed cost can differ
when the fitted distributions differ from held-out demand.

To use the forecaster, train it on daily integer demand and pass the planned
daily features to `demand_from_forecaster`. Include only features available
when orders are placed. Under stockouts, observed
sales provide a lower bound on demand. The solver assumes independent daily
demand conditional on the plan, immediate replenishment, and a single
product. See the [reinforcement learning guide](reinforcement_learning.md)
for the limitations of historical replay and the multi-product extension.

## Conformal demand bands for a whole promotion

Use `forecaster.predict_interval(X_test, alpha=0.1, method="cqr")` after
independent calibration for individual forecast rows. For a promotion with
several days, `campaign_interval` targets coverage of **all days together**.
It calibrates directly from complete held-out campaigns, using the daily
quantiles of the frozen demand forecasts.

This standalone example uses the same forecast for every two-day campaign.

```python
from nextdoor.inventory import DemandDistribution, campaign_interval

plan_laws = (
    DemandDistribution([1, 2, 3], [1, 2, 1]),
    DemandDistribution([6, 9, 12], [1, 2, 1]),
)
history = [[1, 8], [2, 9], [3, 12], [2, 7], [3, 9],
           [1, 10], [4, 11], [2, 13], [1, 14]]
lower, upper = campaign_interval(plan_laws, history, alpha=0.1)
print(lower, upper)  # [0. 4.] [ 5. 14.]
```

For varying plans, use the same fitted model to forecast each historical
campaign from features available at its ordering date. Pass those forecasts
as `calibration_laws` in the same order as the rows of `calibration_paths`.
Each campaign must have the same number of days. For example, given a
frozen model, a future plan, historical plans and matching demand counts:

```python
from nextdoor.inventory import campaign_interval, demand_from_forecaster

future_laws = demand_from_forecaster(model, future_plan)
past_laws = [demand_from_forecaster(model, plan) for plan in historical_plans]
lower, upper = campaign_interval(
    future_laws, calibration_paths, calibration_laws=past_laws, alpha=0.1
)
```

For each campaign the score is the largest distance any day's demand falls
outside its forecast quantiles, with zero for a fully covered campaign.
The method widens both ends by the score at rank
`ceil((n + 1) * (1 - alpha))` among the n calibration campaigns.
It clips the lower bound to zero. Fewer than nine campaigns at 90% give
an unbounded upper limit.

Coverage relies on exchangeability across campaigns. Demand within a
campaign can be correlated. Keep calibration outcomes out of fitting,
tuning and evaluation, and use demand counts that account for stockouts.
The band describes demand uncertainty. The inventory policies continue
to use the full weighted demand distributions.
