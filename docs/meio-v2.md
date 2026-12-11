# v2 guaranteed-service model on the DC + four stores (milestone M3)

**Question.** Does the multi-echelon model get better when it plans from the forecasting engine's quantiles instead
of six months of sales history?

**Setup.** It uses v1's network, costs, lead times and simulator:
- one DC with a 7-day supplier lead time supplying CA_1–CA_4 with a 2-day transit;
- daily base-stock and lost sales at the shelf;
- store holding cost 1.5× the DC's;
- the same hold-out year.

What changes (`iopt.meio.solve_gsm_dist`, `python -m inventory_optimization.network_study`):

| | v1 | v2 |
|---|---|---|
| Demand | trailing 26-week sales mean and std, refreshed every 4 weeks | engine's 10-day quantiles, refreshed weekly |
| Buffer | $z\sigma\sqrt{\tau}$ | quantile of demand over τ days |
| Service levers | one z for DC and stores | DC cycle service level **and** store fill target, set separately |
| DC demand | sum of store sales | engine's CA total for the shape, rescaled to the sum of the store forecasts |

Each policy is simulated under two views of demand: recorded sales, and sales with short stock-outs (≤ 28 days)
filled using the engine's own detector (`iopt.views`).

![v2 frontier vs v1 and today's rule](figures/meio_v2_frontier.png)

## Results

v2's frontier compared with the v1 curve at the same simulated fill (`results/meio_v2_summary.csv`):

| Fill | Inventory $ (sales view) | Inventory $ (stock-outs filled) | Holding cost (sales) | Holding cost (stock-outs filled) |
|---|---|---|---|---|
| 95.0% | **−14%** ($87.7K vs $102.5K) | **−15%** | **+5%** ($24.6K vs $23.4K) | +3% |
| 95.5% | −14% | −15% | +5% | +4% |
| 96.0% | −14% | −15% | +4% | +2% |

1. **v2 holds 14–15% less inventory than v1 at 95–96% fill, but costs 2–5% more to hold.** Its cheapest policies
   protect the DC at 99–99.9% and keep the buffer in the stores. That stock is less in dollars but sits where
   holding is 1.5× dearer. The model minimises holding cost, and on that measure v2 does not beat v1.
2. **v2 reaches fills v1 cannot.** v1 tops out at 96.2% (z = 3). v2 reaches 98.1%, though that costs $159K of
   inventory.
3. **Against today's rule**, v2's cheapest policy gives 94.7% fill (the rule gives 91.9%) with $85.0K of inventory instead of $136.2K
   (−38%), and a holding cost of $23.4K instead of $28.8K (−19%). v1 was already −40% / −36% at the rule's fill. v2's grid does not go
   below 94.7% fill, so there is no v2 point at exactly 91.9%.
4. **The store target does not set the fill.** An 85% store target delivers 94.7% once the DC is protected at 99.9%.
   The levers move fill, but not to the number asked for. This is the calibration gap from M2 again (a backorder
   formula on a lost-sales shelf, and whole units), now with the DC on top. M4 (simulation optimisation) tunes to
   the simulated fill directly.
5. **The fitted families match the normal.** They were run at one DC level with four targets, and their points sit on or next to the normal frontier. For example, 94.7% fill costs $85.0K fitted vs $85.2K normal.

## What did not help (ablations, DC level 99%)

v2's first run, with the DC fixed at 95% and only the store target swept, needed about 7% *more* inventory than v1.
Two causes were suspected. Both were measured, and neither was the cause:

| Fix tried | What it does | Result |
|---|---|---|
| Level correction | scale each store's forecast by its causal sales/forecast ratio (the engine forecasts 14–25% above recorded sales, because it fills stock-outs) | less stock, but fill falls further below target. Ties v1 at 90.7% fill, and needs 8–10% more than v1 at 92.7–94.4% |
| Level-error horizon scaling | measured: 89% of 10-day error variance is a persistent level error, so variance shrinks faster than time at short horizons | store buffers too small, fill drops 5–6 points, and inventory rises. Worse on both measures |

The cause was the **DC's protection level**. v1's single z raises DC and store protection together. With the DC
held at 95% while stores aimed higher, the DC ran short and the stores waited. Giving the DC its own lever fixed it.

## Limits

- The grid is 4 DC levels × 4 store targets. A finer grid would smooth the frontier, but it would not change the
  conclusion.
- The GSM is solved per item and week. Week-to-week changes in the plan are not costed.
- DC demand is rescaled to the store forecasts. Using the engine's total as-is would plan the DC about 11% lower (engine docs/quantiles.md).
