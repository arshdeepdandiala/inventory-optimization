# inventory-optimization

[![CI](https://github.com/arshdeepdandiala/inventory-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/arshdeepdandiala/inventory-optimization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)

A small, tested Python library for single- and multi-echelon inventory policies. It is fed by the
[forecasting engine](https://github.com/arshdeepdandiala/demand-forecast-replenishment)'s demand quantiles and
checked by simulation on a year of held-out Walmart data (M5: one DC, four California stores, 823 food items; the forecasting engine's own headline uses the 819 items with sales before the held-out year).

> **v2 results** ([scorecard](docs/v2-results.md)):
> - **Service you ask for is service you get.** Policies tuned by simulation land within about a point of 90/95/98%
>   fill targets on weeks they never saw. v1's "95%" delivered 89.9%.
> - **Against today's days-of-cover rule:** 94.7% fill instead of 91.9%, with **38% less inventory** ($85.0K vs
>   $136.2K) and **19% lower holding cost**.
> - **Against v1's guaranteed-service model:** 14% less inventory at 95% fill, but 5% more holding cost, because
>   the buffer moves to the stores. Across 7 cost and lead-time scenarios, v2 always holds less stock (6–22%). Whether
>   that stock is cheaper to hold depends on where it sits (−20% to +35%).

> **v2.1: optional C++20 simulation core** ([design and benchmarks](docs/cpp-core.md)). It searches 328 (s, S)
> policies per item for 823 items over 300 weeks in 0.16 s, against 4.3 s for vectorised NumPy (**9.5×** on one
> thread, **28×** on 4). Both engines give identical answers, and a plain `pip install` without a compiler still works.

```python
import inventory_optimization as iopt

q = iopt.demand.read_contract(stores=("CA_1",))  # engine's 10-day quantiles
dist, _ = iopt.demand.fit_quantiles(q)  # normal, gamma or negbin per row
review = dist.mean * 0.7  # demand over R = 7 of the R + L = 10 days
S = iopt.policy.order_up_to_for_fill(dist, review, 0.95)  # (R, S) level
iopt.service.fill_rate(dist, S, review)  # expected fill at that level
```

## 1. Business problem

A grocery chain's planners set safety stock with rules of thumb: a week of cover at the DC and a few days at each
store. They promise a service level that the shelf does not deliver, and they cannot say where in the network a dollar
of stock buys the most availability. v1 answered the "where" for one network. v2 turns it into a library that any
later project can call: [risk-aware sourcing](https://github.com/arshdeepdandiala/supplier-allocation-milp) needs safety stock per supplier lead time.

## 2. Mathematical formulation

**Demand** over a risk horizon of τ days comes from the engine's quantiles, fitted per item and week
(`demand`, IOMS ch. 4.3, 9, 12). The mean scales with τ, and so does the variance (variance proportional to time;
a measured level-error alternative was tested and rejected).

**Single site, periodic review (R, S), lost sales** (`policy`, `service`, IOMS ch. 5, 7). S is the smallest whole level with

$$\beta(S) = 1 - \frac{\mathbb{E}[(D_{R+L} - S)^+] - \mathbb{E}[(D_L - S)^+]}{\mathbb{E}[D_R]} \;\ge\; \beta^*$$

The cost-optimal cycle service level is $b / (b + hR)$ (IOMS ch. 8). The newsvendor uses the critical ratio $(p - c)/(p - s)$ (ch. 11).

**Network: guaranteed-service model** (`meio`, IOMS ch. 10). For each item and week, enumerate the DC's quoted service time $S_0 \in \{0..T_0\}$:

$$\min_{S_0}\; h_0\big(B_0(T_0 - S_0) - \mu_0 (T_0 - S_0)\big) + \sum_k h_k\big(B_k(S_0 + T_k) - \mu_k (S_0 + T_k)\big)$$

$B_0(\tau)$ is the $\alpha_0$ quantile of DC demand over τ days. $B_k(\tau)$ is store k's smallest level meeting fill target $\beta_k$
with daily review. $\alpha_0$ and $\beta_k$ are **two separate levers**. v1 tied both to one z, and separating them was M3's key finding.

**Simulation optimisation** (`simopt`, IOMS ch. 13). Each item gets one safety-stock multiplier, $S = \mu + m (S_\text{formula} - \mu)$,
tuned on simulated demand to the smallest m that meets the target.

**Policy search by simulation** (`fastsim`, v2.1, IOMS ch. 8 and 13). For each item, pick $(s, S)$ from a grid
$S = \lceil \mu_{R+L} + z\,\sigma_{R+L} \rceil$, $s = S - 1 - \mathrm{round}(g\,\mu_R)$ that minimises simulated cost per day,
$h\,\bar I + b\,\text{lost} + K\,\text{orders}$, subject to an optional fill floor. Every candidate sees the same demand path.

## 3. Approach

- **Enumeration, not a MILP.** There are at most $T_0 + 1$ choices per item, so enumeration is exact and vectorised over about 42,000 item-weeks.
- **Simulation as the referee.** The repo has a day-by-day lost-sales simulator for one site (`simulate_periodic`) and for the network (`simulate`, with DC rationing). Every claim is made at equal *simulated* fill.
- **Two demand views.** Recorded sales, and sales with short stock-outs filled (`views`, which reuses the engine's detector). Conclusions held in both.
- **A C++ core for the hot loop.** Simulation-based search is the bottleneck, so `fastsim` runs it in an
  optional C++20 core (pybind11, `std::thread`, 16 policies side by side per item). NumPy is the reference engine,
  and CI checks that the two agree exactly ([cpp-core](docs/cpp-core.md)).
- **Honest ablations.** Fixes that did not work stay in the repo, with their numbers ([network](docs/meio-v2.md)).

## 4. Results

| Milestone | Finding | Detail |
|---|---|---|
| M2 calibration | The formula on the engine's quantiles hits 98% within 0.3 points on CA_1. It over-delivers at 90% (+4.5). Fitted families do not beat the normal. | [calibration](docs/calibration.md) |
| M3 network | A separate DC service level is the lever. 14–15% less stock than v1 at 95–96% fill, but 2–5% more holding cost. | [network](docs/meio-v2.md) |
| M4 simopt | Backtest tuning gives +1.2 / −0.5 / −1.0 points at 90/95/98% on unseen weeks, at about 5% more stock than the formula. | [simopt](docs/simopt.md) |
| M5 scorecard | Calibration mostly met (slow movers miss by 1.5–2.6). Clear win vs the rule. Mixed vs v1. | [v2 results](docs/v2-results.md) |
| v2.1 C++ core | Policy search 9.5× faster on one thread and 28× on 4, with identical results. The M4 study runs in 5.7 s instead of 28.9 s; most of that gain came from a NumPy fix found by profiling. | [cpp-core](docs/cpp-core.md) |

![v2 frontier vs v1 and today's rule](docs/figures/meio_v2_frontier.png)

## 5. Sensitivity

The v2 frontier against v1 at 95% fill (`results/meio_v2_sensitivity.csv`):

| Scenario | Inventory $ | Holding cost |
|---|---|---|
| Base (stores 1.5× DC holding, DC lead 7, store lead 2) | −14% | +4% |
| Store holding = DC | −20% | −20% |
| Store holding = 2× DC | −8% | +35% |
| DC lead 3 / 14 days | −19% / −6% | −10% / +19% |
| Store lead 1 / 4 days | −7% / −22% | +17% / −13% |

## 6. Limitations and next steps

- **Slow movers** (< 0.5 units/day) still miss fill targets by 1.5–2.6 points. Next step: pool them by demand class before tuning.
- **Network simulation optimisation is not done yet.** Store targets do not set store fill in the network, so the two levers should be tuned by simulation, as M4 did for one site.
- **Lead-time variability** is in the library (IOMS ch. 6) but not simulated. The simulators use fixed lead times.
- **The C++ core covers one site.** The two-echelon simulator with DC rationing is still NumPy, and it is the next candidate.
- **Out of scope by design:** more than one DC, transshipment, capacity, MOQs, joint replenishment and stochastic-service models.

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/inventory-optimization
cd inventory-optimization
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,engine]"                       # engine: the second demand view
python -m inventory_optimization.data                # download M5 (~50 MB), build the 4-store network
python -m inventory_optimization.calibration         # M2, ~4 min
python -m inventory_optimization.network_study       # M3, ~25 min (--sensitivity: ~4 min)
python -m inventory_optimization.simopt_study        # M4, ~6 s (~30 s before v2.1)
python -m inventory_optimization.analysis            # v1 study, ~1 min
pip install ./cpp                                    # optional C++ core (needs a C++20 compiler)
python benchmarks/bench_fastsim.py                   # C++ vs NumPy timings, ~1 min
```

`pytest` runs 76 tests on small hand-made data, with no download needed. Without the C++ core, the 9 parity tests skip.

## Appendix: the v1 study (v1.0.0)

The v1 question was where to hold safety stock across the DC and its stores. At today's 91.9% store fill, the guaranteed-service model needed
**40% less inventory** and **36% lower holding cost** than the days-of-cover rule. It is kept here unchanged as the library's first worked example.

### v1.1 Business problem

A grocery chain runs one regional distribution centre (DC) that replenishes four stores. Today every location sizes its own buffer with a rule of thumb: the DC keeps a week of safety stock, and each store keeps a few days. Nobody asks whether the same protection could be bought more cheaply by holding it somewhere else. Stock at the DC is cheaper to hold and is shared by all four stores (risk pooling), but it is a few days further from the shelf.

**Question:** for each item, where in the network should safety stock sit, and how much, so that every store can still serve its customers from the shelf at the target service level for the lowest total holding cost?

### v1.2 Mathematical formulation

Guaranteed-service model (Graves and Willems, 2000), solved item by item on a two-echelon network. Each location runs a daily base-stock policy.

#### Data

Public **M5** dataset: department **FOODS_3** at the four California stores **CA_1 to CA_4** (about 820 items each). The DC's demand is the sum of the four stores' demand, so any correlation between stores is kept rather than assumed away. Demand statistics come from a trailing 26-week window, refreshed every 4 weeks, so a policy never sees its own future. The last 364 days are held out for the simulation check.

#### Sets

| Symbol | Meaning |
| --- | --- |
| $J = \{0\} \cup K$ | locations: the DC (0) and the stores $K = \{1,\dots,4\}$ |
| $I$ | items, each solved independently |

#### Parameters (per item)

| Symbol | Meaning | Value |
| --- | --- | --- |
| $T_0$ | supplier-to-DC replenishment time | 7 days |
| $T_k$ | DC-to-store transit time | 2 days |
| $\mu_k, \sigma_k$ | mean and std of daily demand at store $k$ | from data |
| $\sigma_0$ | std of daily DC demand (sum of the stores) | from data |
| $h_0, h_k$ | daily holding cost per unit at the DC and at a store | $h_k = 1.5\,h_0$ (shelf space, handling) |
| $z$ | safety factor (demand bound), 1.65 for 95% | |
| $S_{\max}$ | longest service time the DC may quote, $= T_0$ | |

#### Decision variables

| Symbol | Meaning |
| --- | --- |
| $S_0$ | outbound service time the DC promises its stores (days), integer, $0 \le S_0 \le T_0$ |
| $\tau_j$ | net replenishment time of location $j$: the time its safety stock must cover |

The stores serve customers straight from the shelf, so their outbound service time is $0$. The supplier is assumed reliable, so the DC's inbound service time is $0$.

#### Model

```math
\begin{aligned}
\min_{S_0}\quad & h_0\, z\, \sigma_0 \sqrt{\tau_0} \;+\; \sum_{k \in K} h_k\, z\, \sigma_k \sqrt{\tau_k} \\
\text{s.t.}\quad & \tau_0 = T_0 - S_0 && \text{(DC covers what it does not pass on)} \\
& \tau_k = S_0 + T_k && \forall k \in K \quad \text{(store waits for the DC, then transit)} \\
& S_0 \in \{0, 1, \dots, T_0\}
\end{aligned}
```

The safety stock at location $j$ is $SS_j = z\,\sigma_j\sqrt{\tau_j}$, and its base-stock level is $B_j = \mu_j \tau_j + SS_j$.

#### Modelling choices

- **Why guaranteed service.** Each location promises a service time and holds enough stock to keep that promise under "normal" demand (bounded by $z\sigma\sqrt{\tau}$). This turns a hard stochastic network problem into a small deterministic optimisation. It is the model behind commercial multi-echelon tools, so it is worth knowing well.
- **The answer is usually all or nothing.** The objective is concave in $S_0$ (a sum of square roots of linear terms), so the minimum is at an end point: either the DC holds stock and promises immediate service ($S_0 = 0$), or it holds none and passes its whole lead time to the stores ($S_0 = T_0$). With integer service times we still enumerate all $T_0 + 1$ values, which is exact and instant, and the results show how often each end wins.
- **Risk pooling, measured.** If store demands were independent, $\sigma_0 = \sqrt{\sum_k \sigma_k^2}$, which is less than $\sum_k \sigma_k$. That gap is why central stock is cheaper. Using the real aggregate series instead of the formula captures correlation, such as all four stores selling more on SNAP days.
- **Why not per-store service times.** The DC quotes one service time to all stores, which is how a DC actually runs its schedule. Per-store quotes add little on a symmetric network.

#### Baseline (current practice)

Fixed days of cover at every location: the DC holds 7 days of its average demand as safety stock and each store holds 3 days of its own, with base-stock levels $B_j = \mu_j \tau_j + SS_j$ and $S_0 = 0$.

#### How the answer is checked

The model's service promise is an approximation (normal demand, bounded by $z$). Every policy is simulated day by day on the 364 held-out days. The simulation includes the DC rationing stock across stores when it runs short, lost sales at the store and the real lead times. It reports the store fill rate and the average inventory value at each echelon. The headline compares policies at equal store fill rate.

#### Scope guard

Out of scope: more than one DC, transshipment between stores, capacity limits, order batching and forecasting, which is in [demand-forecast-replenishment](https://github.com/arshdeepdandiala/demand-forecast-replenishment). Demand statistics are plain historical mean and std, so this repo isolates the *placement* question.

### v1.3 Approach and solver choice

**No solver needed, on purpose.** With one DC service time per item and integer days, the model has $T_0 + 1 = 8$ candidate solutions per item. Evaluating all of them for 823 items is a single NumPy expression and is exact. A MILP or dynamic program (the usual GSM solution on larger trees) would add machinery without changing the answer, and the code says where that would be needed.

**Simulation as the referee.** The model's cost is a planning estimate: normal demand, bounded by $z$. The simulator (`simulate.py`) runs every policy day by day on the held-out year, with lost sales at the shelf, fair-share rationing at the DC when it runs short, and levels refreshed every 4 weeks. Policies are compared at the **same store fill rate** by sweeping $z$ and interpolating, so no policy wins just by buying more service.

### v1.4 Results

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

### v1.5 Sensitivity and scenario analysis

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

### v1.6 Limitations (and what v2 did about them)

v2 added negative-binomial and gamma demand (M2), replaced history with the engine's forecasts (M1–M3), and added
lead-time variability to the library. The v1 list as written:

- **Normal demand bounds.** Slow and lumpy items need a discrete (Poisson or negative binomial) treatment or a minimum shelf quantity. This is the biggest gap between the model and the shelf.
- **One DC service time for all stores, no transshipment, no capacity.** Per-store service times and capacity would turn enumeration into a small MILP (Pyomo + HiGHS, as in [supplier-allocation-milp](https://github.com/arshdeepdandiala/supplier-allocation-milp)).
- **Assumed lead times and costs.** The sensitivity shows the conclusion is robust, but real ERP lead-time distributions (not just means) would add a lead-time-variability term to σ.
- **Historical mean and std, no forecast.** Plugging in the forecasting repo's errors for σ would shrink every buffer further. The two repos together form the full demand → placement pipeline.
- **Next:** production planning is in [capacitated-lot-sizing](https://github.com/arshdeepdandiala/capacitated-lot-sizing).

## Related projects

Sister repos: [demand-forecast-replenishment](https://github.com/arshdeepdandiala/demand-forecast-replenishment), [supplier-allocation-milp](https://github.com/arshdeepdandiala/supplier-allocation-milp), [capacitated-lot-sizing](https://github.com/arshdeepdandiala/capacitated-lot-sizing). Portfolio and case studies: [arshdeepsingh.ca](https://arshdeepsingh.ca).
