# inventory-optimization: plan for the inventory library (core repo 2)

This repo becomes **inventory-optimization** (package `inventory_optimization`, imported as `iopt`), a small, tested Python library for single- and multi-echelon inventory
policies. It replaces the v1 study code (formerly `src/multi_echelon/`; the GSM is now `inventory_optimization.meio`). The v1 study (GSM on one DC + four stores) becomes
the library's first worked example, so its results and its v1.0.0 release stay.

The library reads demand only from the forecasting engine's contract,
[`forecasts/quantiles.csv.gz`](https://github.com/arshdeepdandiala/demand-forecast-replenishment/blob/main/forecasts/quantiles.csv.gz).
Later repos use it: risk-aware sourcing needs safety stock per supplier lead time, and the Streamlit capstone calls
it for what-if questions.

Book: Vandeput, *Inventory Optimization: Models and Simulations* (IOMS). Chapters are cited per module.

## 1. Why: the gap v1 left open

v1's headline was the same 91.9% store fill with 40% less inventory than a days-of-cover rule. Its own README
names the weak spot:

> A planning z = 1.645 ("95%") delivers 89.9% store fill in simulation. Slow movers under 0.5 units a day
> reach only 66%.

So the formula promises 95% and the shelf delivers 90%. The cause is normal demand on slow, lumpy items, plus
historical mean and std instead of a forecast. v2 has to close that gap and show it in dollars.

**Two targets, measured on the same held-out year as v1:**

1. **Calibration:** a policy built to deliver X% fill gets within ±1 point of X% in simulation, for X = 90, 95 and 98,
   including slow movers. v1 misses by 5 points at 95%.
2. **Business impact:** inventory $ and holding cost at equal simulated store fill, against today's rule
   ($136.2K) and v1 GSM ($81.4K). It is reported under the two demand views from the engine (recorded sales, and
   short stock-outs filled), because that turned out to matter there.

## 2. What the library does (modules)

| Module | What it does | IOMS |
| --- | --- | --- |
| `iopt.demand` | Reads `quantiles.csv.gz`. Fits a distribution per item: normal, gamma, negative binomial, or empirical from the quantiles. Picks the family by quantile fit. Scales risk-horizon demand to any τ days. | ch. 4.3, 9, 12 |
| `iopt.service` | Cycle service level, expected units short and fill rate for any of those distributions (normal loss function, and discrete loss sums for NB and empirical) | ch. 4.1, 7 |
| `iopt.policy` | (R, S), (s, Q) and (R, s, S): order-up-to and reorder points for a target CSL or fill rate, or minimum cost (holding + shortage). Optional stochastic lead time | ch. 1, 5, 6, 8 |
| `iopt.newsvendor` | Single-period critical ratio, for the perishable and seasonal cases | ch. 11 |
| `iopt.meio` | Guaranteed-service model for serial and distribution networks. It takes the v1 code, generalised: the demand bound is a fitted τ-day quantile instead of $z\sigma\sqrt{\tau}$, and there are per-location service targets | ch. 10 |
| `iopt.simulate` | One day-by-day simulator for a single site or a network: lost sales or backorders, DC rationing, review calendars. It takes the v1 simulator, generalised | ch. 5.3, 7.5, 10.5 |
| `iopt.simopt` | Simulation optimisation: tune each item's S (or z) until simulated fill meets the target. This is the fallback when formulas are off | ch. 13 |

Every function is typed, documented and tested against a worked example from the book or a closed-form case.
The public API is small enough for one page of the README.

## 3. Formulation changes vs v1

**Demand bound.** v1 uses $SS_j = z\,\sigma_j\sqrt{\tau_j}$. The library uses the fitted distribution of τ-day demand
$D_j(\tau)$:

$$B_j = F^{-1}_{D_j(\tau_j)}(\alpha_j), \qquad SS_j = B_j - \mathbb{E}[D_j(\tau_j)]$$

**GSM** stays an enumeration over the DC's service time $S_0 \in \{0, \dots, T_0\}$ (exact, instant):

$$\min_{S_0}\; h_0\, SS_0(T_0 - S_0) + \sum_{k} h_k\, SS_k(S_0 + T_k)$$

The safety-stock terms are no longer square roots, so the problem is no longer always concave. The enumeration
does not care, and the results report whether the all-or-nothing pattern from v1 survives.

**Service targets.** Fill rate $\beta$ instead of $z$. For a store with an (R, S) policy, the expected units short
per cycle are $\mathbb{E}[(D(R+L) - S)^+]$, computed exactly for the fitted distribution, and $S$ is the smallest
level with $1 - \mathbb{E}[\text{short}]/\mathbb{E}[D(R)] \ge \beta$ (IOMS ch. 7).

**τ-scaling.** The contract gives quantiles of 10-day demand. Shorter or longer τ are scaled with mean ∝ τ and
variance ∝ τ (independence, IOMS 4.3). The simulation shows whether that holds, and a measured exponent replaces
it if it doesn't.

**DC demand.** The DC's demand is the sum of the stores' demand. The engine produces it as its own series
(store_id `CA`), so correlation between stores is kept, as in v1.

## 4. Data

- Forecasting engine, extended in M1: `quantiles.csv.gz` for CA_1, CA_2, CA_3, CA_4 and the CA total, FOODS_3,
  with the same 52 hold-out origins. The engine already takes the store as a parameter. M1 adds the total and
  runs it.
- Actual demand for the simulation: the same M5 slice as v1.
- Costs and lead times: v1's stated assumptions ($h_k = 1.5\,h_0$, $T_0 = 7$, $T_k = 2$), plus a lead-time
  variability scenario.

## 5. Milestones (one PR each)

1. **Engine for all stores.** In the forecasting repo: a store argument through every stage, the CA total
   series, and quantiles for 5 series. In this repo: rename the package to `inventory_optimization`, move the v1 code under
   `meio` / `simulate` with its tests still passing, and add the contract reader.
2. **Single-site policies.** `demand`, `service`, `policy` and `newsvendor`, with book-example tests. Then the
   calibration check on CA_1: target vs simulated fill by sales-velocity band, normal vs fitted distributions.
3. **MEIO generalised.** GSM with fitted demand bounds and fill-rate targets, stochastic lead time, and the network
   simulator API.
4. **Simulation optimisation.** Per-item S tuning to a fill target, and when it is worth it over formulas.
5. **Analysis.** Calibration gap closed or not, $ at equal fill vs today's rule and v1 GSM, under both demand views,
   with sensitivity on cost ratio, lead times and lead-time variability.
6. **Ship.** README v2 with an API page and usage examples, release v2.0.0 (same repo, so versions continue), and
   a career kit with the website card.

## 6. Scope guard

Out of scope, on purpose:
- more than one DC, and transshipment between stores;
- capacity limits and order batching / MOQs;
- multi-item joint replenishment;
- stochastic-service MEIO models (Clark-Scarf);
- a PyPI release (install from GitHub is enough).

Each can be a "next step" line.

## 7. Decisions for review

1. **Repo name (decided):** `multi-echelon-inventory` is renamed to `inventory-optimization` in GitHub settings.
   GitHub redirects old links, and history and the v1.0.0 release stay.
2. **Calibration target ±1 point** at 90/95/98% fill, judged on the recorded-sales view.
3. **The DC series comes from the engine** (forecast of the CA total), not from summing store quantiles, which
   would need a correlation model.
