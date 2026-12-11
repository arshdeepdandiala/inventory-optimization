# v2 results against the plan (milestone M5)

The [plan](v2-plan.md) set two targets on the same hold-out year as v1. This page scores them. The detail is in
[calibration](calibration.md) (M2), [network](meio-v2.md) (M3) and [simulation optimisation](simopt.md) (M4).

## Target 1: calibration, ±1 point at 90/95/98% fill, slow movers included

CA_1 with weekly review and lost sales. Simulated fill minus the target, overall (slowest band in brackets):

| Policy | 90% | 95% | 98% |
|---|---|---|---|
| v1 habit (z = 1.645 "95%", network) | | −5.1 (slow movers −29) | |
| Formula on the engine's quantiles (M2, full year) | +4.5 (+1.8) | +1.7 (−0.9) | **+0.0** (−2.3) |
| Simulation optimisation, backtest (M4, unseen half-year) | **+1.2** (−1.5) | **−0.5** (−2.6) | **−1.0** (−2.5) |

**Verdict: mostly met.** With simulation optimisation, overall fill lands within about a point of every target.
v1's 5-point miss, and its 66% fill for slow movers, are gone. Slow movers (< 0.5 units/day, 56 items) still miss
by 1.5–2.6 points, so the "slow movers included" part is not met.

## Target 2: dollars at equal fill against today's rule and v1

DC + four stores, recorded sales (`results/meio_v2_summary.csv`):

| | Fill | Inventory | Holding cost/yr |
|---|---|---|---|
| Today's rule (DC 7 days + stores 3 days of cover) | 91.9% | $136.2K | $28.8K |
| v1 GSM, same fill as the rule | 91.9% | $81.4K (−40%) | $18.5K (−36%) |
| v2 cheapest policy | 94.7% | $85.0K (−38%) | $23.4K (−19%) |
| v1 GSM at 95% | 95.0% | $102.5K | $23.4K |
| v2 frontier at 95% | 95.0% | **$87.7K (−14% vs v1)** | $24.6K (+5% vs v1) |

With short stock-outs filled, the numbers are −15% on inventory and +3% on holding cost against v1 at 95%.

**Verdict: the inventory saving is real, but a holding-cost saving is not shown at the base cost ratio.** v2 beats today's
rule by a wide margin. Against v1 it holds 14–15% less stock at 95–96% fill in both demand views. But it puts that stock in the stores,
so the yearly holding cost is 2–5% higher.

## Sensitivity: v2 frontier vs v1 at 95% fill (`results/meio_v2_sensitivity.csv`)

| Scenario | Inventory $ | Holding cost |
|---|---|---|
| Base (stores 1.5× DC holding, DC lead 7, store lead 2) | −14% | +4% |
| Store holding = DC | −20% | **−20%** |
| Store holding = 2× DC | −8% | +35% |
| DC lead 3 days | −19% | **−10%** |
| DC lead 14 days | −6% | +19% |
| Store lead 1 day | −7% | +17% |
| Store lead 4 days | −22% | **−13%** |

v2 always holds less stock in dollars, by 6–22%. Whether that is cheaper to hold depends on where it sits. v2's
cheapest policies protect the DC at 99–99.9% and buffer at the stores. That wins when store stock is not much dearer
than DC stock, or when the DC's lead time is short. It loses when store stock is much dearer, or when the DC waits
two weeks for its supplier. The sensitivity grid uses only DC levels of 99% and 99.9%. A lower DC level in the
2× case may narrow that +35%. It was not run, to keep within the hour.

## What the library adds, whatever the verdicts

- One demand contract from the forecasting engine, validated on read. It caught an engine bug on day one.
- Fill-rate-based policies, a newsvendor and a cost-optimal service level, each tested against closed forms.
- A GSM with separate DC and store levers. Its most useful finding is that **the DC's own service level drives the
  network**. v1's single z hid that.
- Simulation optimisation that makes a promised service level a delivered one.

## Not done

- **Lead-time variability:** `with_lead_time_variability` is in the library. The simulators use fixed lead times,
  so its effect is not measured.
- **Simulation optimisation for the network:** M3's store targets do not set store fill. Tuning the two network
  levers by simulation is the natural next step.
