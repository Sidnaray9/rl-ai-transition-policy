# FRED data - series, transformations, provenance

Four US series, downloaded from FRED (Federal Reserve Bank of St. Louis,
<https://fred.stlouisfed.org/>) as CSV with the default `observation_date,VALUE`
layout. They are used **only** for the plausibility check in
`empirical_ranges.py` (→ `results/final/empirical_ranges.{txt,json,md}`).
Nothing in the model is estimated or calibrated from them.

| model variable | FRED series | description | native frequency | transformation applied |
|---|---|---|---|---|
| `u` | [`UNRATE`](https://fred.stlouisfed.org/series/UNRATE) | Civilian unemployment rate | monthly | percent ÷ 100, averaged within quarter |
| `d` | [`GFDEGDQ188S`](https://fred.stlouisfed.org/series/GFDEGDQ188S) | Federal debt held by the public, % of GDP | quarterly | percent ÷ 100 (model `d = 1.0` means 100% of GDP) |
| `r` | [`DGS10`](https://fred.stlouisfed.org/series/DGS10) | 10-year Treasury constant-maturity yield | daily (business days) | percent ÷ 100, averaged within quarter |
| `g` | [`GDPC1`](https://fred.stlouisfed.org/series/GDPC1) | Real GDP, chained 2017 dollars | quarterly | quarterly log-difference, `log(GDPC1_t / GDPC1_{t-1})` |

## Coverage as downloaded

* **UNRATE** (Civilian unemployment rate) - 942 observations, quarterly coverage 1948Q1–2026Q3 (315 quarters). 1 row dropped as `.`. Downloaded 2026-08-21.
* **GFDEGDQ188S** (Federal debt held by the public, % of GDP) - 241 observations, quarterly coverage 1966Q1–2026Q1 (241 quarters). Downloaded 2026-08-21.
* **DGS10** (10-year Treasury constant-maturity yield) - 16,144 observations, quarterly coverage 1962Q1–2026Q3 (259 quarters). 719 rows dropped as `.`. Downloaded 2026-08-23.
* **GDPC1** (Real GDP (chained 2017 $), quarterly log-difference) - 318 observations, quarterly coverage 1947Q2–2026Q2 (317 quarters). Downloaded 2026-08-21.

`DGS10` is a daily series and carries `.` on non-trading days; those rows are
dropped before aggregation (719 of 16,863 rows). Quarterly
averaging uses whatever observations a quarter contains.

## The one comparison that is not what it looks like

**`r` is a stylised effective borrowing cost, not the 10-year Treasury yield.**
In `ai_transition_env` the state variable `r` is a single effective rate on the
entire outstanding debt stock - it stands in for the whole debt-service channel,
including the maturity structure, the average coupon on legacy issuance and any
risk premium. `DGS10` is the closest single observable with the right order of
magnitude and cyclical shape, and it is used for that reason alone. The average
rate actually paid on US federal debt is materially below the contemporaneous
10-year yield for most of this sample, because the stock turns over slowly.

Any sentence of the form "the model's `r` is the 10-year Treasury yield" is
wrong. The correct claim is that the model's `r` occupies a plausible range for
an effective sovereign borrowing cost.

## Two windows, deliberately

Every comparison reports both:

* **FULL** - each series' own history. Answers *is this value possible at all?*
* **20-YEAR** - 2006Q1–2025Q4. Matches the model's 80-quarter horizon. Answers
  *is a value SUSTAINED at this level for twenty years plausible?*

The distinction matters: a value that occurred in a single quarter of 1982 is
not evidence that the same value is plausible for eighty consecutive quarters.
The 20-year window is the binding comparison for anything the model holds
steady across its horizon.

That comparison is made explicit by a third construct in §3 of
`empirical_ranges.txt`: every 80-quarter **rolling window** in each
series' full history, so the model's sustained mean is judged against every
twenty-year stretch the US has actually had, not just the most recent one.
This is what separates `g` - whose quarter-by-quarter range overlaps US
experience but whose sustained mean has no US precedent at all - from `d`,
whose sustained mean sits comfortably inside it.

## Reproduction

```bash
python empirical_ranges.py
```

Reads only these four CSVs and the 35 saved v2 policies. Trains nothing.
