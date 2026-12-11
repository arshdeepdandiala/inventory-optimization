# Data

This project uses the public **M5 Forecasting** dataset (Walmart daily unit sales, Jan 2011 to
May 2016). No employer or customer data is used.

```bash
python -m inventory_optimization.data
```

This downloads a public mirror of M5 (about 50 MB) into `data/raw/`, keeps department FOODS_3 at
the four California stores, and writes `data/processed/network.npz`. Neither folder is committed.

| | |
| --- | --- |
| Stores (served by one DC) | CA_1, CA_2, CA_3, CA_4 |
| Department | FOODS_3, 823 items |
| Days | 2011-01-29 to 2016-05-22 (1,941) |
| Hold-out | last 364 days |

A store-item is "not on sale" (NaN) before its first recorded price at that store. DC demand is
the sum of the four stores' demand, so correlation between stores is kept.

**Risk pooling in the data.** The median ratio σ_DC / Σ σ_store is **0.58**. Fully independent
stores would give 0.50 and perfectly correlated stores 1.00, so pooling at the DC helps, but less
than the textbook independence assumption suggests.

## Assumptions (varied in the sensitivity analysis)

| Parameter | Value |
| --- | --- |
| Unit cost | 70% of the item's average training-period price |
| DC holding cost | 20% of unit cost per year |
| Store holding cost | 1.5× the DC's (shelf space, handling, shrink) |
| Supplier → DC lead time $T_0$ | 7 days |
| DC → store transit $T_k$ | 2 days |
| Demand statistics | trailing 26 weeks, refreshed every 4 weeks |
