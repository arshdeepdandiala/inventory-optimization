# inventory-optimization

Decide where to hold safety stock across a distribution centre (DC) and the stores it supplies,
and show what that is worth against each location keeping its own buffer.

> **Result:** on a year of held-out Walmart data (one DC, four stores, 823 items), placing safety stock with a guaranteed-service model gives the same 91.9% store fill rate as today's days-of-cover rule with **40% less inventory** and **36% lower holding cost**.

> **v2 in progress:** this repo (formerly `multi-echelon-inventory`) is becoming **inventory-optimization**, the portfolio's inventory library. See the [plan](docs/v2-plan.md). v1 results below are unchanged; the v1 guaranteed-service code now lives in `inventory_optimization.meio`.
>
> ```python
> import inventory_optimization as iopt
> q = iopt.demand.read_contract(stores=("CA_1", "CA"))  # quantiles from the forecasting engine
> dist, _ = iopt.demand.fit_quantiles(q)                # normal, gamma or negative binomial per row
> S = iopt.policy.order_up_to_for_fill(dist, dist.mean * 0.7, 0.95)  # (R, S) level for 95% fill
> ```
>
> M2 result ([calibration](docs/calibration.md)): policies built from the engine's quantiles hit a 98% fill target
> within 0.3 points on CA_1. At 90% and 95% they over-deliver by up to 4.5 points, because the textbook fill formula
> assumes backorders and the store loses sales.
>
> M3 result ([network](docs/meio-v2.md)): with the engine's quantiles and a separate DC service level, the network
> holds 14–15% less inventory than v1 at 95–96% fill, but the holding cost is 2–5% higher, because the buffer moves
> into the stores.
>
> M4 result ([simulation optimisation](docs/simopt.md)): tuning each item's safety stock by replaying 26 weeks of sales
> brings fill within about a point of the 90/95/98% targets on unseen weeks. It costs about 5% more stock at equal
> fill, so its value is calibration, not cost.
>
> Scorecard against the plan, with sensitivity: [v2 results](docs/v2-results.md).

## 1. Business problem

A grocery chain runs one regional distribution centre (DC) that replenishes four stores. Today every location sizes its own buffer with a rule of thumb: the DC keeps a week of safety stock, and each store keeps a few days. Nobody asks whether the same protection could be bought more cheaply by holding it somewhere else. Stock at the DC is cheaper to hold and is shared by all four stores (risk pooling), but it is a few days further from the shelf.

**Question:** for each item, where in the network should safety stock sit, and how much, so that every store can still serve its customers from the shelf at the target service level for the lowest total holding cost?

## 2. Mathematical formulation

Guaranteed-service model (Graves and Willems, 2000), solved item by item on a two-echelon network. Each location runs a daily base-stock policy.

### Data

Public **M5** dataset: department **FOODS_3** at the four California stores **CA_1 to CA_4** (about 820 items each). The DC's demand is the sum of the four stores' demand, so any correlation between stores is kept rather than assumed away. Demand statistics come from a trailing 26-week window, refreshed every 4 weeks, so a policy never sees its own future. The last 364 days are held out for the simulation check.

### Sets

| Symbol | Meaning |
| --- | --- |
| $J = \{0\} \cup K$ | locations: the DC (0) and the stores $K = \{1,\dots,4\}$ |
| $I$ | items, each solved independently |

### Parameters (per item)

| Symbol | Meaning | Value |
| --- | --- | --- |
| $T_0$ | supplier-to-DC replenishment time | 7 days |
| $T_k$ | DC-to-store transit time | 2 days |
| $\mu_k, \sigma_k$ | mean and std of daily demand at store $k$ | from data |
| $\sigma_0$ | std of daily DC demand (sum of the stores) | from data |
| $h_0, h_k$ | daily holding cost per unit at the DC and at a store | $h_k = 1.5\,h_0$ (shelf space, handling) |
| $z$ | safety factor (demand bound), 1.65 for 95% | |
| $S_{\max}$ | longest service time the DC may quote, $= T_0$ | |

### Decision variables

| Symbol | Meaning |
| --- | --- |
| $S_0$ | outbound service time the DC promises its stores (days), integer, $0 \le S_0 \le T_0$ |
| $\tau_j$ | net replenishment time of location $j$: the time its safety stock must cover |

The stores serve customers straight from the shelf, so their outbound service time is $0$. The supplier is assumed reliable, so the DC's inbound service time is $0$.

### Model

```math
\begin{aligned}
\min_{S_0}\quad & h_0\, z\, \sigma_0 \sqrt{\tau_0} \;+\; \sum_{k \in K} h_k\, z\, \sigma_k \sqrt{\tau_k} \\
\text{s.t.}\quad & \tau_0 = T_0 - S_0 && \text{(DC covers what it does not pass on)} \\
& \tau_k = S_0 + T_k && \forall k \in K \quad \text{(store waits for the DC, then transit)} \\
& S_0 \in \{0, 1, \dots, T_0\}
\end{aligned}
```

The safety stock at location $j$ is $SS_j = z\,\sigma_j\sqrt{\tau_j}$, and its base-stock level is $B_j = \mu_j \tau_j + SS_j$.

### Modelling choices

- **Why guaranteed service.** Each location promises a service time and holds enough stock to keep that promise under "normal" demand (bounded by $z\sigma\sqrt{\tau}$). This turns a hard stochastic network problem into a small deterministic optimisation. It is the model behind commercial multi-echelon tools, so it is worth knowing well.
- **The answer is usually all or nothing.** The objective is concave in $S_0$ (a sum of square roots of linear terms), so the minimum is at an end point: either the DC holds stock and promises immediate service ($S_0 = 0$), or it holds none and passes its whole lead time to the stores ($S_0 = T_0$). With integer service times we still enumerate all $T_0 + 1$ values, which is exact and instant, and the results show how often each end wins.
- **Risk pooling, measured.** If store demands were independent, $\sigma_0 = \sqrt{\sum_k \sigma_k^2}$, which is less than $\sum_k \sigma_k$. That gap is why central stock is cheaper. Using the real aggregate series instead of the formula captures correlation, such as all four stores selling more on SNAP days.
- **Why not per-store service times.** The DC quotes one service time to all stores, which is how a DC actually runs its schedule. Per-store quotes add little on a symmetric network.

### Baseline (current practice)

Fixed days of cover at every location: the DC holds 7 days of its average demand as safety stock and each store holds 3 days of its own, with base-stock levels $B_j = \mu_j \tau_j + SS_j$ and $S_0 = 0$.

### How the answer is checked

The model's service promise is an approximation (normal demand, bounded by $z$). Every policy is simulated day by day on the 364 held-out days. The simulation includes the DC rationing stock across stores when it runs short, lost sales at the store and the real lead times. It reports the store fill rate and the average inventory value at each echelon. The headline compares policies at equal store fill rate.

### Scope guard

Out of scope: more than one DC, transshipment between stores, capacity limits, order batching and forecasting, which was repo 2. Demand statistics are plain historical mean and std, so this repo isolates the *placement* question.

## 3. Approach and solver choice

**No solver needed, on purpose.** With one DC service time per item and integer days, the model has $T_0 + 1 = 8$ candidate solutions per item. Evaluating all of them for 823 items is a single NumPy expression and is exact. A MILP or dynamic program (the usual GSM solution on larger trees) would add machinery without changing the answer, and the code says where that would be needed.

**Simulation as the referee.** The model's cost is a planning estimate: normal demand, bounded by $z$. The simulator (`simulate.py`) runs every policy day by day on the held-out year, with lost sales at the shelf, fair-share rationing at the DC when it runs short, and levels refreshed every 4 weeks. Policies are compared at the **same store fill rate** by sweeping $z$ and interpolating, so no policy wins just by buying more service.

## 4. Results

At today's store fill rate of **91.9%**:

| Policy | DC inventory | Store inventory | Total inventory | Holding cost / year |
| --- | ---: | ---: | ---: | ---: |
| Today's rule: DC 7 days, stores 3 days | $95.7K | $40.5K | $136.2K | $28.8K |
| All safety stock at the stores | $0 | $81.1K | $81.1K | $22.4K (−22%) |
| **Guaranteed-service model** | $43.8K | $37.7K | **$81.4K (−40%)** | **$18.5K (−36%)** |

![Holding cost vs fill rate](docs/figures/frontier.png)

![Where the stock sits](docs/figures/where_stock_sits.png)

- **The same availability with 40% less stock.** The rule parks a week of safety stock at the DC, which is $96K of mostly idle inventory.
- **DC buffer beyond a few days buys almost nothing.** In the rule-of-thumb grid, raising DC cover from 7 to 10 days moves store fill from 91.9% to 92.1% and adds $38K of stock. Raising *store* cover from 3 to 5 days moves fill to 95.2%. Availability is decided at the shelf.
- **Placement matters for cost, not just quantity.** Putting all safety stock at the stores needs the same total inventory as the model, but costs 21% more to hold, because store space is dearer. The model keeps the pooled buffer at the DC, where it is cheap and shared, and holds only the transit-time buffer at the stores.
- **All or nothing, as theory predicts.** With these costs, 99% of items choose $S_0 = 0$ (the DC holds stock) and the rest choose $S_0 = T_0$. No item picks a middle value.

## 5. Sensitivity and scenario analysis

| Change | Items holding stock at the DC | Inventory saving vs today's rule, same fill |
| --- | ---: | ---: |
| Store holding = DC holding (×1.0) | 63% | 38% |
| Store holding ×1.25 | 90% | 39% |
| **Base case (×1.5)** | **99%** | **40%** |
| Store holding ×2.0 | 100% | 41% |
| Supplier lead time 3 days | 86% | 55% |
| Supplier lead time 14 days | 100% | 27% |
| DC→store transit 1 day | 100% | 38% |
| DC→store transit 4 days | 90% | 44% |

- **The switch point is the cost ratio.** With equal holding costs, the pooling benefit ($\sigma_0 \approx 0.58 \sum \sigma_k$) almost exactly offsets the longer lead time to the shelf, so a third of items flip to holding at the stores. As soon as stores cost 25% more to hold, central stock wins for 90% of items.
- **Short supplier lead times make the rule look worst** (55% saving), because 7 days of DC cover is then far more than the 3-day replenishment needs.
- **The saving is 27–55% in every scenario tested** (`results/sensitivity.csv`).

**Formula vs reality.** A planning $z = 1.645$ ("95%") delivers 89.9% store fill in simulation. The gap comes from slow movers, where normal demand is a poor fit (store-items selling under 0.5 units a day reach only 66% fill under today's rule, against 95% for items selling 2 or more a day), and from demand growth between the statistics window and the next refresh. This is why every comparison is made at equal *simulated* fill, not at equal $z$.

## 6. Limitations and next steps

- **Normal demand bounds.** Slow and lumpy items need a discrete (Poisson or negative binomial) treatment or a minimum shelf quantity. This is the biggest gap between the model and the shelf.
- **One DC service time for all stores, no transshipment, no capacity.** Per-store service times and capacity would turn enumeration into a small MILP (Pyomo + HiGHS, as in repo 1).
- **Assumed lead times and costs.** The sensitivity shows the conclusion is robust, but real ERP lead-time distributions (not just means) would add a lead-time-variability term to σ.
- **Historical mean and std, no forecast.** Plugging in repo 2's forecast errors for σ would shrink every buffer further. The two repos together form the full demand → placement pipeline.
- **Next:** production planning (capacitated lot sizing) is repo 4.

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/inventory-optimization
cd inventory-optimization
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m inventory_optimization.data       # download M5 (~50 MB) and build the 4-store network
python -m inventory_optimization.analysis   # tables in results/, charts in docs/figures/ (~1 min)
```

`pytest` runs the tests on small hand-made data, with no download needed.
