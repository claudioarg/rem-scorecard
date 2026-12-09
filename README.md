# REM scorecard: how good are Argentina's market forecasts?

Every month Argentina's central bank (BCRA) publishes the *Relevamiento de Expectativas de
Mercado* (REM), a survey of professional forecasters. This project checks the median forecast of
**monthly inflation** and of the **wholesale exchange rate** against what actually happened.

Data: target months 2017-01 to 2026-10 (inflation) and 2026-11 (exchange rate), downloaded on
2026-12-08.

## Findings

**Inflation**

| Months ahead | Bias (pp) | RMSE / naive RMSE | Diebold-Mariano p |
|---:|---:|---:|---:|
| 0 | -0.08 | 0.31 | 0.03 |
| 1 | 0.18 | 0.51 | 0.03 |
| 3 | 0.56 | 0.63 | 0.16 |
| 6 | 0.95 | 0.65 | 0.21 |

- The survey has a smaller squared error than the naive benchmark at every horizon, but the
  difference is statistically significant (5%) only for the current and the next month.
- From 3 to 6 months ahead it **under-predicts** inflation, by 0.56 to 0.95 percentage points per
  month on average (p between 0.03 and 0.05).
- The Mincer-Zarnowitz test rejects "unbiased and efficient" at every horizon.

![Inflation error by year](results/inflation_error_by_year.png)

**Exchange rate**

- RMSE is 48% to 61% of a random walk's. The difference is significant at 5% from 2 to 6 months
  ahead (p = 0.07 at 1 month).
- No significant average bias.
- It is not a stable ranking: in 2026, 3 months ahead, the random walk did better.

Full tables are in [`results/`](results).

## Method

- **Errors** are actual minus forecast, so a positive bias means the forecast was too low.
- **No look-ahead in the benchmark.** The survey closes at the end of month *t*. For inflation the
  naive forecast is the CPI of *t-1*, the last one published. For the exchange rate it is the
  average of month *t*, which is already observable.
- **Overlapping forecasts** make errors autocorrelated, so tests use Newey-West variances.
- **Diebold-Mariano** with the Harvey-Leybourne-Newbold small-sample correction.
- **Mincer-Zarnowitz** regression for inflation only; on a trending level such as the exchange
  rate it would be misleading.

## Limitations

- Several horizons are tested, so a p-value close to 0.05 is weak evidence.
- Argentina changed regime several times in the sample, and large episodes drive squared errors.
- The naive benchmark is a low bar. Comparing against an AR model is the obvious next step.
- It uses today's version of the BCRA history file, not each report as first published.
- The median hides disagreement between forecasters.

## Reproduce

```bash
pip install -r requirements.txt
python run.py --download   # fetches the data again and rebuilds results/
pytest
```

New data will change the numbers above.

## Sources and related work

- [REM, BCRA](https://www.bcra.gob.ar/relevamiento-expectativas-mercado-rem/) and the BCRA statistics API
  (`api.bcra.gob.ar/estadisticas/v4.0`).
- Related projects: [rem-bcra-api](https://github.com/facundoallia/rem-bcra-api) (serves REM
  data), [feval](https://github.com/ogrnz/feval) (forecast evaluation tests). No code was copied.

Built with AI assistance.
