# Does a 95% policy deliver 95%? Calibration on CA_1 (v2, milestone M2)

v1's weak spot was calibration: a policy planned with z = 1.645 ("95%") delivered 89.9% fill in simulation, and slow
movers only 66%. M2 builds the single-site part of the library and asks the same question with the forecasting
engine's quantiles.

**Setup.** Store CA_1, FOODS_3 (823 items), the 51 weekly reviews of the hold-out year. Every Monday the store
orders up to S, which arrives 3 days later (R = 7, L = 3, lost sales). S is the smallest whole level whose expected
fill rate reaches the target, from the engine's 10-day demand distribution (`iopt.policy.order_up_to_for_fill`,
IOMS ch. 7):

$$\beta(S) = 1 - \frac{\mathbb{E}[(D_{R+L} - S)^+]}{\mathbb{E}[D_R]}$$

Two demand models feed it:
- **normal**: the contract's mean and normal-equivalent std (the v1 habit);
- **fitted**: for each row, the normal, gamma or negative binomial that best fits q50 … q99 (`iopt.demand.fit_quantiles`,
  IOMS ch. 9). On CA_1 the fit picks gamma for 55% of rows, normal for 28% and negative binomial for 17%.

The simulation replays recorded sales day by day (`iopt.simulate.simulate_periodic`), with a 2-week warm-up.
Reproduce with `python -m inventory_optimization.calibration` (about 4 minutes).

![Simulated minus target fill by velocity band](figures/calibration.png)

## Results

| Target | Simulated fill, normal | Simulated fill, fitted | Slowest band (< 0.5/day, 56 items) | Inventory $, normal / fitted |
|---|---|---|---|---|
| 90% | 94.5% | 94.6% | 91.8% / 91.1% | $29.6K / $29.8K |
| 95% | 96.7% | 96.9% | 94.1% / 93.7% | $34.9K / $35.9K |
| 98% | **98.0%** | **98.3%** | 95.7% / 95.8% | $41.2K / $43.5K |

1. **v1's undershoot is gone.** No target is missed by more than 2.3 points in any velocity band, and slow movers
   reach 91–96%. v1 is not a like-for-like comparison (a network with historical mean and std), but its 95% plan
   delivered 89.9% overall and 66% for slow movers.
2. **At 98% the ±1-point goal is met** overall and in every band except the slowest (−2.2).
3. **At 90% and 95% the policy over-delivers** by 4.5 and 1.7–1.9 points, so it holds more stock than the target
   asks for.
4. **The family does not matter here.** At equal simulated fill, the fitted families need 0.5–2.5% *more* inventory
   than the normal (e.g. $31.0K vs $30.9K at 95%). The normal-equivalent std is read off the same quantiles, so
   it already carries most of the shape, and the 10-day sums of most items are not very skewed.

## Where the over-delivery comes from: the formula, not the forecast

`results/calibration_in_model.csv` removes the forecast from the question. Demand is Poisson and its distribution
is known exactly, S comes from the same formula, and the simulation uses lost sales:

| Rate (units/day) | Target | Formula fill | Simulated fill (lost sales) |
|---|---|---|---|
| 10 | 90% | 90.1% | 93.8% |
| 10 | 95% | 95.6% | 96.9% |
| 10 | 98% | 98.2% | 98.6% |
| 2 | 90% | 90.5% | 93.1% |
| 0.3 | 90% | 93.6% | 94.5% |

The formula assumes backorders: units short in one cycle are served from the next delivery. With lost sales those
units are never shipped, so the next cycle starts with more stock. A backorder simulation (not in the repo) matches
the formula to 0.1 point, so the gap is the lost-sales effect. It is largest at low targets, where shortages are
frequent. For the slowest items, whole units add a second effect: S can only move in steps of one, and one unit is
5–10 points of fill.

The real-data gaps (+4.5, +1.8 and +0.1 points at 90/95/98%) have the same pattern and size as these in-model gaps
(+3 to +4.5, +2 to +3 and +0.6 to +1.2). So the engine's quantiles are about right, and the remaining error is the
policy formula.

A side check with the engine's demand views (short stock-outs filled, or all filled) moved fill by about
0.3 points or less, so recorded sales are not what drives the gap.

> **Update after M4** ([simopt](simopt.md)): tuning in-model, which corrects only the formula, removed 1.8 of the
> 4.6 points at 90%. So the formula explains under half the gap on real demand, and forecast error explains the rest.
> The in-model check above still holds for known demand.

## What this means for the plan

- **Calibration target.** Met at 98%. Not met at 90% and 95%, and the reason is understood: a backorder formula
  applied to a lost-sales store.
- **Closing it.** Two options: a lost-sales fill formula, or simulation optimisation, which tunes S per item until
  simulated fill meets the target (M4, IOMS ch. 13). M4 is already planned and handles whole units too, so it is
  the better fix. M2 keeps the textbook formula, because it is the safe side and it is what interviewers expect to see.
- **Distribution family.** It is not worth its complexity on 10-day sums at a store. It may still matter at the DC
  (longer τ) or with shorter review periods. M3 will keep both and report it.
