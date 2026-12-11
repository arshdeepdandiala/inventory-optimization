# Simulation optimisation: hitting the fill target (v2, milestone M4)

M2 showed that the textbook fill formula misses on CA_1. It over-delivers by 4.6 points at a 90% target and 1.8 at
95%, and slow movers fall short at 98%. M4 tries the IOMS ch. 13 fix: stop trusting the formula, simulate, and tune.

**Method** (`iopt.simopt`, `python -m inventory_optimization.simopt_study`, about 30 seconds):
- Each item gets one safety-stock multiplier m, so $S = \text{mean} + m\,(S_\text{formula} - \text{mean})$, with m
  on a grid from 0 to 2. The smallest m whose simulated fill reaches the target wins.
- **In-model:** demand is drawn from the item's own forecast distribution (negative binomial with the forecast's
  mean and variance, 300 weeks). It uses no history, so it only corrects the formula.
- **Backtest:** the item's real sales are replayed over the first 26 weeks of the hold-out year. That also
  corrects forecast error. Items that sold fewer than 20 units in that window keep their in-model m.
- All three policies are scored on the **last 25 weeks**, which no tuning saw.

![Gap to target by policy](figures/simopt.png)

## Results (test half, CA_1)

| Target | Formula | In-model simopt | Backtest simopt | Inventory $: formula / in-model / backtest |
|---|---|---|---|---|
| 90% | 94.6% | 92.9% | **91.2%** | $28.2K / $26.6K / $23.7K |
| 95% | 96.8% | 96.4% | **94.5%** | $33.5K / $34.0K / $29.0K |
| 98% | **98.2%** | 98.4% | 97.0% | $39.7K / $43.7K / $36.2K |

1. **Backtest simopt gets the store within about a point of every target**: +1.2, −0.5 and −1.0. The formula is
   off by +4.6, +1.8 and +0.2. If a buyer promises a service level, this is the policy that keeps the promise.
2. **The formula's bias explains under half the gap.** In-model tuning, which fixes only the formula, removes
   1.8 of the 4.6 points at 90%. The rest is forecast error on real demand, which only the backtest sees. This
   corrects M2, which had attributed most of the gap to the formula.
3. **Simulation optimisation is not cheaper at equal fill.** Where the two can be compared on the formula's curve,
   tuned policies hold about 5% *more* inventory for the same fill. Examples: in-model 96.4% at $34.0K against the
   formula's $32.4K, and backtest 97.0% at $36.2K against $34.3K. Per-item tuning on 26 weeks is noisy, and the
   noise costs stock. Its value is calibration, not cost.
4. **Slow movers stay hard.** Items under 0.5 units a day miss by 1.5–2.6 points with the backtest, because few
   units means few tuning signals and steps of one whole unit.

## When it is worth it

- **Use it** when a service level is a contract, or when planners stop trusting a system whose 95% delivers 97%.
- **Skip it** when the goal is minimum cost. Set the formula's target lower instead: the formula's 90% delivers
  94.6% for $28.2K.
- **Next:** pool slow movers by demand class before tuning (one m per class), and tune the network's DC and
  store levers the same way (M3 showed store targets do not set store fill).
