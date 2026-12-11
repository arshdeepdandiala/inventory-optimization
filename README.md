# multi-echelon-inventory

Decide where to hold safety stock across a distribution centre (DC) and the stores it supplies,
and show what that is worth against each location keeping its own buffer.

> Status: formulation under review. Data, model and analysis come next.

## 1. Business problem

A grocery chain runs one regional distribution centre (DC) that replenishes four stores. Today every location sizes its own buffer with a rule of thumb: the DC keeps a week of safety stock, and each store keeps a few days. Nobody asks whether the same protection could be bought more cheaply by holding it somewhere else. Stock at the DC is cheaper to hold and is shared by all four stores (risk pooling), but it is a few days further from the shelf.

**Question:** for each item, where in the network should safety stock sit, and how much, so that every store can still serve its customers from the shelf at the target service level for the lowest total holding cost?

## 2. Mathematical formulation

Guaranteed-service model (Graves and Willems, 2000), solved item by item on a two-echelon network. Each location runs a daily base-stock policy.

### Data

Public **M5** dataset: department **FOODS_3** at the four California stores **CA_1 to CA_4** (about 820 items each). The DC's demand is the sum of the four stores' demand, so any correlation between stores is kept rather than assumed away. Demand statistics come from the last 26 weeks of the training period. The last 364 days are held out for the simulation check.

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
_TBD after the formulation is reviewed._

## 4. Results
_TBD._

## 5. Sensitivity and scenario analysis
_TBD._

## 6. Limitations and next steps
_TBD._

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/multi-echelon-inventory
cd multi-echelon-inventory
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```
