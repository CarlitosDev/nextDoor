# When should nextDoor order ahead of a promotion?

**Recommendation.** Keep nextDoor as the demand forecaster. Add an inventory decision after it. Start with one product at one store, a known promotion calendar, limited daily deliveries and stock that carries into tomorrow. Learn a replenishment policy in simulation. For this small example, use exact dynamic programming to decide whether the learned policy is any good. If the exact solution remains cheap, use it directly.

This is a proposed experiment. The runnable example uses synthetic daily demand. The repository does not contain the retailer histories needed to validate savings.

## Run the benchmark

From the repository root, run the packaged implementation on 10,000 independent synthetic campaigns.

```bash
uv run python benchmarks/inventory_control.py
uv run python benchmarks/inventory_control.py --delivery-limit 15
```

Import the demand adapter, quantile policy, exact solver, sampled Q learner and replay scorer from
`nextdoor.inventory`. The benchmark shows how to combine them. The code blocks below derive
the same experiment step by step.

## 1. A two-day example you can check by hand

A store starts empty. It can receive five units each morning. Demand is one today and nine tomorrow. Each unsold unit costs £1 per night and each lost sale costs £8 in missed contribution. The promotion ends tomorrow with no salvage credit.

| Rule | Receive today | Carry overnight | Receive tomorrow | Lost sales | Total cost |
|---|---:|---:|---:|---:|---:|
| Cover today's demand | 1 | 0 | 5 | 4 | £32 |
| Prepare for the peak | 5 | 4 | 5 | 0 | £4 |

Both rules have **perfect forecasts**. The £28 difference comes entirely from what the store does with them. The fourth extra unit today costs £1 to carry and saves £8 tomorrow. Remove the delivery limit and both rules can achieve zero cost. This is a useful negative control.

For a single period with lost demand cost p and leftover cost h, write z for stock after delivery and D for demand. The expected cost is

$$
L(z)=E[p(D-z)^+ + h(z-D)^+],\qquad u^+=\max(u,0).
$$

For integer demand, one more unit changes expected cost by
$L(z+1)-L(z)=(p+h)F(z)-p$. Take the first z where this is nonnegative, then clip to feasible stock. With these costs the quantile is 8/9. The existing [quantile implementation](src/nextdoor/forecaster.py) already supports this rule. Subtract on-hand stock before placing an order.

| Decision | Appropriate first method |
|---|---|
| Choose k, kernel or features after seeing full demand labels | Score all candidates on historical origins. Use supervised model selection. |
| Choose one intervention with only its outcome observed and no carryover | Consider a contextual bandit if assignment probabilities and coverage support comparison. |
| Choose deliveries that change future stock and feasible orders | Sequential control. Compare planning and reinforcement learning. |
| Choose discounts that change demand and future buying | First identify demand responses to interventions. Neighbour similarity alone cannot answer that question. |

## 2. Define the environment before training

One episode is a fixed T-day campaign. Each morning observe day t and opening units i. The planned calendar is fixed, so t identifies the day's forecast. Choose integer receipt a, available immediately. Demand d then arrives. Sell min(i+a,d), lose any unmet demand, and carry remaining stock j forward. There are no backorders, substitutions or delayed deliveries.

$$
0\le a\le\min(B,C-i),\quad j=(i+a-d)^+,\quad
c_t=p(d-i-a)^++hj.
$$

C is shelf capacity and B is the daily delivery cap. Charge h on the final day as a clearance cost in place of overnight holding. Use zero terminal value. Costs are incremental penalties in pounds, with no separate purchase charge. If accounting uses revenue, purchasing and salvage instead, reconstruct net cash flows and avoid counting lost margin twice.

Minimise total undiscounted cost. An RL library that maximises return should receive reward equal to negative cost and discount 1 for this finite episode. In cost notation the Bellman recursion is

$$
V_T(i)=0,\quad
Q_t(i,a)=E_{D_t}[c_t(i,a,D_t)+V_{t+1}((i+a-D_t)^+)],\quad
V_t(i)=\min_{a\ \mathrm{feasible}} Q_t(i,a).
$$

The extra term prices the future value of stock. For one extra unit at z, add
$E[\mathbf{1}_{D_t\le z}(V_{t+1}(z+1-D_t)-V_{t+1}(z-D_t))]$
to the single-day cost difference. This explains why a fixed quantile can order too little before a peak.

Assume daily demand is independent conditional on the fixed plan and unaffected by replenishment. If a busy morning predicts a busy week, include a demand signal available at decision time in the state and model its transition. If the plan varies across episodes, supply the remaining calendar or recompute the table for each plan. A table keyed only by day and stock cannot distinguish two calendars.

## 3. Build a runnable experiment

Copy the Python blocks in order into one notebook or a temporary script and run with the project environment from [usage.md](usage.md). Only NumPy and the existing package are needed. The functions below assume internally generated, integer unit counts.

### A. Convert neighbours into a demand simulator

Generate 40 historical weeks of uncensored units and a seven-day upcoming plan. The last feature is a planned promotion flag. The generator is kept separate so we can later score policies on fresh demand, outside their fitted model.

```python
import numpy as np
from nextdoor import NextDoorForecaster

capacity, limit = 15, 5
p, h = 8, 1
stock = np.arange(capacity + 1)
orders = np.arange(limit + 1)
available = stock[:, None] + orders
valid = available <= capacity

def features(day, promo):
    angle = 2 * np.pi * day / 7
    return np.column_stack((np.sin(angle), np.cos(angle), promo))

def rate(x):
    return 2.0 + 0.5 * x[:, 0] + 7 * x[:, 2]

rng = np.random.default_rng(42)
days = np.arange(280)
x = features(days, rng.binomial(1, 0.3, len(days)))
y = rng.poisson(rate(x))
plan = features(np.arange(7), [0, 0, 1, 1, 0, 0, 0])
model = NextDoorForecaster(k_neighbours=15, random_state=42)
model.train_nn(x, y.astype(float))

def law(row):
    explanation = model.explain(row)
    d = np.asarray(explanation.targets)
    w = np.asarray(explanation.weights)
    if (d.ndim != 1 or d.shape != w.shape or not np.isfinite(d).all()
            or (d < 0).any() or (d != np.floor(d)).any()):
        raise ValueError("Expected nonnegative integer demand")
    if not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError("Invalid neighbour weights")
    return d.astype(int), w / w.sum()

laws = tuple(law(row) for row in plan)
print("Effective neighbours", [round(1 / (w @ w), 1) for _, w in laws])
```

For each day, the distribution puts probability w on each neighbour's original unit count. Duplicate targets contribute their combined mass. Use the targets directly, even when the point forecast averages on a transformed scale. Do not sample uniformly inside a prediction interval. A coverage interval does not specify tail probabilities. The effective count measures weight concentration and cannot rule out missing extreme events.

### B. Write the baseline and the exact solver

Each policy has shape (days, capacity + 1). Entry [t, i] is the order. The intermediate array has axes opening stock, order, demand outcome. Mask over-capacity orders before taking the minimum. The optional policy argument evaluates an existing rule without improving it.

```python
def myopic(distributions):
    def target(d, w):
        idx = np.argsort(d)
        return d[idx[np.searchsorted(np.cumsum(w[idx]), p / (p + h))]]
    levels = np.array([target(d, w) for d, w in distributions])
    return np.clip(levels[:, None] - stock, 0, np.minimum(limit, capacity - stock))

def backup(d, weights, future):
    balance = available[:, :, None] - d
    left = np.maximum(balance, 0)
    lost = np.maximum(-balance, 0)
    # Infeasible rows may exceed the table bounds before masking.
    total = p * lost + h * left + future[np.minimum(left, capacity)]
    return np.where(valid, total @ weights, np.inf)

def solve(distributions, policy=None):
    future = np.zeros(len(stock))
    rows = ()
    for t in reversed(range(len(distributions))):
        q = backup(*distributions[t], future)
        action = q.argmin(axis=1) if policy is None else policy[t]
        if (not np.issubdtype(action.dtype, np.integer)
                or action.shape != stock.shape or (action < 0).any()
                or (action > limit).any() or (stock + action > capacity).any()):
            raise ValueError("Infeasible policy")
        future = q[stock, action]
        rows = (action,) + rows
    return np.stack(rows), float(future[0])

greedy = myopic(laws)
optimal, optimum = solve(laws)
from nextdoor.inventory import InventoryConfig, demand_from_forecaster, myopic_policy

config = InventoryConfig(capacity, limit, p, h)
assert np.array_equal(greedy, myopic_policy(config, demand_from_forecaster(model, plan)))
```

The returned scalar is expected episode cost starting empty. The exact expectation uses every neighbour. For T days, capacity C, delivery cap B and k neighbours this takes O(T(C+1)(B+1)k) operations. It is exact **under the fitted demand distribution**. It has no access to tomorrow's realised demand.

### C. Learn Q from simulated transitions

Use finite-horizon fitted Q iteration with a table. Working backwards, draw N demands for each day. For every feasible state and action, average the observed cost plus the best learned continuation cost. Each table cell minimises squared error to those sampled targets, so the regression fit is just their mean. The same draw can be reused across actions because demand is exogenous. This provides full simulated coverage without exploratory orders in a store.

$$
\widehat Q_t(i,a)=\frac1N\sum_{n=1}^N
\left[c_t^{(n)}+\min_{a'\in A(j_n)}\widehat Q_{t+1}(j_n,a')\right].
$$

```python
def learn(distributions, n, seed):
    if not isinstance(n, int) or n < 1:
        raise ValueError("Positive integer sample count required")
    sampler = np.random.default_rng(seed)
    samples = tuple(
        (sampler.choice(d, size=n, p=w), np.full(n, 1 / n))
        for d, w in distributions
    )
    return solve(samples)[0]

learned = learn(laws, n=512, seed=23)
policies = {"quantile": greedy, "sampled Q": learned, "exact": optimal}
for name, policy in policies.items():
    cost = solve(laws, policy=policy)[1]
    print(name, "fitted cost", round(cost, 3), "gap", round(cost - optimum, 3))
```

This is the simplest model-based RL experiment here. With a table and simulated demand it is also Monte Carlo approximation of the same planning recursion. It cannot improve on the exact minimum in the fitted model. The point is to measure the price of approximating expectations before moving to a larger simulator. Increasing N reduces sampling noise but cannot correct biased demand.

### D. Evaluate on identical unseen paths

Freeze the tables. Use independent draws from the original synthetic generator, without neighbour resampling. Each policy sees only day and its own opening stock. Keep the same path for all three to isolate action differences. This scorer independently implements the stock accounting.

```python
def replay(policy, paths):
    opening = np.zeros(len(paths), dtype=int)
    costs = np.zeros(len(paths))
    lost = np.zeros(len(paths))
    for t, demand in enumerate(paths.T):
        received = policy[t, opening]
        supply = opening + received
        sold = np.minimum(supply, demand)
        opening = supply - sold
        lost = lost + demand - sold
        costs = costs + p * (demand - sold) + h * opening
    return costs, 1 - lost.sum() / paths.sum() if paths.sum() else np.nan

paths = np.random.default_rng(91).poisson(rate(plan), size=(10000, len(plan)))
reference = replay(greedy, paths)[0]
for name, policy in policies.items():
    costs, fill = replay(policy, paths)
    saving = reference - costs
    radius = 1.96 * saving.std(ddof=1) / np.sqrt(len(paths))
    print(name, "mean cost", round(costs.mean(), 3), "fill", round(fill, 4),
          "mean saving", round(saving.mean(), 3), "+/-", round(radius, 3))
```

Positive saving means lower cost than the quantile rule. The approximate 95% interval covers independent path noise conditional on one fitted model and plan. It excludes training uncertainty and uncertainty about the simulator. The best policy under the fitted law can lose on another distribution.

### E. Run regression checks

```python
certain = lambda d: (np.array([d]), np.ones(1))
toy = (certain(1), certain(9))
assert solve(toy)[0][0, 0] == 5
assert solve(toy)[1] == 4
assert solve(toy, policy=myopic(toy))[1] == 32
assert solve((certain(0),))[0][0, 0] == 0
assert solve((certain(9),))[1] == 32
for policy in (greedy, learned, optimal):
    assert np.all((policy >= 0) & (policy <= limit))
    assert np.all(policy + stock <= capacity)
    assert solve(laws, policy=policy)[1] >= optimum - 1e-9
assert np.array_equal(greedy[-1], optimal[-1])
```

Also check capacity, the independent scorer and sensitivity to sampling.

```python
assert myopic((certain(capacity + 1),))[0, capacity] == 0
assert replay(myopic(toy), np.array([[1, 9]]))[0].item() == 32
assert replay(solve(toy)[0], np.array([[1, 9]]))[0].item() == 4
for n in (8, 32, 128, 512):
    gaps = [solve(laws, policy=learn(laws, n, s))[1] - optimum for s in range(20)]
    print(n, "mean gap", round(float(np.mean(gaps)), 3),
          "worst gap", round(max(gaps), 3))
```

## 4. What happened when run locally

These figures describe the seeds above. All costs are pounds per seven-day campaign, starting empty. Fill is total units sold divided by total demand.

| Policy | Expected cost under neighbours | Fresh synthetic cost | Fill | Saving vs daily rule |
|---|---:|---:|---:|---:|
| Daily 8/9 quantile | 49.56 | 71.40 | 72.82% | — |
| Sampled Q, 512 draws, seed 23 | 36.99 | 49.73 | 85.44% | 21.67 ± 0.26 |
| Exact planning | 36.99 | 49.73 | 85.44% | 21.67 ± 0.26 |

**The evidence favours looking ahead. It gives no reason to replace the exact solver with RL at this scale.** The fitted model also substantially understates cost on fresh paths. Investigate demand calibration before spending effort on a more sophisticated learner.

Across seeds 0–19 the mean fitted cost gap to exact planning was £0.408, £0.245, £0.161 and £0.049 for 8, 32, 128 and 512 draws respectively. The worst gap at 512 was £0.222. One matching run is insufficient evidence of convergence.

For a sensitivity check, change limit to 15 at the top and rerun A through D only. The two-day assertions in E assume a five-unit cap. The fresh-path advantage of planning fell to £0.815. It need not vanish for stochastic demand because unwanted leftovers cannot be returned. In the deterministic two-day case a cap of 15 permits receipts of one and nine for zero cost.

## 5. Move from a demonstration to a retailer experiment

### Establish what is observable

Forecast stress tests with isolated rows cannot represent inventory trajectories. A total for a whole promotion also cannot be treated as a daily demand observation. Obtain daily records or redesign the decision period to match observed totals and explicitly model intervening stock movements.

| Record | Required fields and checks |
|---|---|
| Episode key | Store, SKU, campaign, local trading date and decision timestamp. Require unique daily rows and investigate gaps. |
| Plan as known then | Versioned price, discount, display, calendar, scheduled deliveries and order cutoffs. Exclude revised plans unavailable at the cutoff. |
| Stock ledger | Opening units, placed orders, receipts, sales, transfers, returns, write-offs and closing stock. Reconcile conservation daily and check the next opening balance. |
| Demand evidence | Stockout times, on-shelf availability, rejected orders or an external demand estimate, plus label availability time. |
| Economics | Lost contribution, storage, clearance, delivery fees, capacity, pack size and lead time in consistent units. Agree a service floor independently of cost. |

Observed sales S equal min(D, available stock) in the toy model. Selling the last five units tells us only that D was at least five. Treating five as the truth rewards policies that stock too little. With a censored count model, an uncensored observation contributes log P(D=s) and a sellout at b contributes log P(D≥b). Validate against high-availability periods and stress-test multiple plausible tails. Removing all sellouts can itself bias the sample. If demand remains unidentified, report scenario ranges and avoid claims about realised lost sales.

### Rebuild each historical decision honestly

1. Sort by decision time. Build rolling-origin splits using target availability including reporting delays, campaign groups and SKU IDs. Hold out whole campaigns. Verify that no campaign straddles the evaluation window and every training label was known before ordering.
2. Fit preprocessing and the metric on the fit window. Use a later tuning window for k and policy settings. Reserve separate calibration rows if reporting intervals. Freeze all choices before the final evaluation. The example fixes k in advance.
3. Build each plan from an as-of snapshot. When future plans are uncertain, integrate over possible updates. Avoid supplying actual later weather, orders or demand signals to earlier decisions. Remove any historical store-order feature determined by the very policy being replaced.
4. Start competing policies from identical opening stock and outstanding orders. Replay uncensored exogenous demand only where defensible. Otherwise label results as simulations. Resample whole demand paths or shared campaign shocks to test dependence across days and stores.
5. Compare the current ordering rule, daily quantile, a tuned order-up-to rule covering the next peak, exact planning where feasible and sampled Q. Give each the same information and constraints. Report paired cost differences, fill, stockout days, clearance, worst-decile cost and decision latency. Bootstrap paired differences by independent campaign or time block. Break out rare promotions and new SKUs.
6. Require a pre-agreed cost improvement over the strongest feasible baseline with acceptable service and tail risk. Run in shadow mode first. Log inputs, model version, recommendations, actual orders and overrides. Shadow recommendations alone cannot establish causal savings. Use a controlled pilot before changing allocation at scale.

### When approximate RL becomes useful

Suppose ten products share a truck. Even ignoring lead times, 16 inventory levels each give $16^{10}$ joint stock configurations per day. First try a simpler optimisation baseline. For each SKU compute its single-item Q table. At each morning choose the feasible vector of orders minimising the sum of those Q values subject to the truck limit. This is a multiple-choice knapsack problem. It anticipates per-item peaks but ignores future competition for space.

If that approximation is costly in simulation, learn a shared continuation value. A concrete first implementation would follow these steps.

1. Represent state with days remaining, on-hand and inbound units by delivery date, upcoming demand quantiles, remaining shared capacity and costs. For one-day lead time, receive yesterday's order before observing state and put today's order into tomorrow's pipeline. Test that it cannot satisfy today's demand.
2. Generate feasible candidate allocations from the knapsack rule, the incumbent and random pack-sized transfers between products. Always include a feasible fallback. Reject violations before scoring. Record the candidate set because the learned optimum is limited to those choices.
3. Simulate diverse trajectories and save day, state, allocation, immediate cost, next state and terminal flag. Split by episode. For each day working backwards, fit a regression model to cost plus the minimum **frozen next-day** prediction over feasible next allocations. Terminal targets contain only final cost. Start with a tree regressor and one model per day. Include the proposed allocation as input.
4. At inference score feasible candidates and take the lowest predicted cost. Regenerate simulations around that policy, retain broad coverage and repeat until validation cost stops improving. Track errors on rare peaks and compare with the exact table on tiny instances. Never use unrestricted minimisation over unseen historical actions as evidence of safety.
5. Fall back to the incumbent on missing state, invalid allocations, unsupported demand contexts or timeouts. Keep discount decisions fixed throughout. A pricing experiment needs evidence about how customers respond to changed prices.

### Repository implementation

| Location | Responsibility |
|---|---|
| [Inventory policies](src/nextdoor/inventory.py) | Inventory configuration, demand adapter, quantile rule, exact solver, sampled Q and path replay. |
| [Benchmark](benchmarks/inventory_control.py) | Seeded demand simulation and paired policy evaluation. |
| [Tests](tests/test_inventory.py) | Hand-solvable cases, exhaustive tiny-instance policy search and integration with the forecaster. |

Retailer backtests still require timestamped demand and stock histories. Add coverage for delayed labels, grouped splits, censored observations and as-of decision features when those data are available.

Start with the exact solver and the daily rule. Advance to shared-capacity RL only if the retailer data supports the simulator and the simpler planning baseline leaves a measurable gap.
