"""Forecast evaluation. Errors are always actual minus forecast: positive means under-prediction."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

MIN_OBS = 24


def build_panel(forecasts, actuals, relative=False, naive_lag=1):
    """Join each forecast with the outcome and with a naive benchmark.

    The survey closes at the end of month t. The benchmark is "the target equals the last
    value known then": CPI of t-1 for inflation (naive_lag=1), because CPI of t is not out yet,
    and the average of month t for the exchange rate (naive_lag=0), which is quoted daily.
    With relative=True errors are measured as a percentage of the outcome.
    """
    panel = forecasts.copy()
    panel["horizon"] = [(t - s).n for s, t in zip(panel["survey"], panel["target"])]
    panel["actual"] = panel["target"].map(actuals)
    panel["naive"] = (panel["survey"] - naive_lag).map(actuals)
    panel = panel.dropna(subset=["actual", "naive"])
    scale = 100 / panel["actual"] if relative else 1
    panel["error"] = (panel["actual"] - panel["forecast"]) * scale
    panel["naive_error"] = (panel["actual"] - panel["naive"]) * scale
    return panel.sort_values(["horizon", "survey"]).reset_index(drop=True)


def hac_mean(values, lags):
    """Mean with a Newey-West test of mean = 0 (overlapping forecasts autocorrelate errors)."""
    values = np.asarray(values, dtype=float)
    fit = sm.OLS(values, np.ones_like(values)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
    return fit.params[0], fit.pvalues[0]


def diebold_mariano(error, benchmark_error, horizon):
    """p-value for equal squared-error loss, with the Harvey-Leybourne-Newbold correction.

    horizon counts months ahead of the survey month; horizon 0 is a one-step forecast.
    """
    loss = np.asarray(error) ** 2 - np.asarray(benchmark_error) ** 2
    n, h = len(loss), horizon + 1
    centred = loss - loss.mean()
    # Bartlett weights keep the variance estimate positive.
    variance = centred @ centred / n
    for k in range(1, h):
        variance += 2 * (1 - k / h) * (centred[k:] @ centred[:-k]) / n
    statistic = loss.mean() / np.sqrt(variance / n)
    statistic *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return 2 * stats.t.sf(abs(statistic), df=n - 1)


def mincer_zarnowitz(actual, forecast, lags):
    """Regress actual on forecast. An unbiased, efficient forecast has alpha=0 and beta=1."""
    fit = sm.OLS(np.asarray(actual), sm.add_constant(np.asarray(forecast))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
    joint = fit.wald_test((np.eye(2), np.array([0.0, 1.0])), use_f=True, scalar=True)
    return fit.params[0], fit.params[1], float(joint.pvalue)


def scorecard(panel, levels=True):
    """One row per horizon. levels=False skips Mincer-Zarnowitz (misleading on trending series)."""
    rows = []
    for horizon, group in panel.groupby("horizon"):
        if len(group) < MIN_OBS:
            continue
        lags = int(horizon) + 1
        bias, bias_p = hac_mean(group["error"], lags)
        rmse = np.sqrt(np.mean(group["error"] ** 2))
        rmse_naive = np.sqrt(np.mean(group["naive_error"] ** 2))
        row = {
            "horizon": int(horizon),
            "n": len(group),
            "bias": bias,
            "bias_p": bias_p,
            "mae": group["error"].abs().mean(),
            "median_abs_error": group["error"].abs().median(),
            "rmse": rmse,
            "rmse_naive": rmse_naive,
            "rmse_ratio": rmse / rmse_naive,
            "dm_p": diebold_mariano(group["error"], group["naive_error"], int(horizon)),
        }
        if levels:
            row["mz_alpha"], row["mz_beta"], row["mz_p"] = mincer_zarnowitz(
                group["actual"], group["forecast"], lags)
        rows.append(row)
    return pd.DataFrame(rows)


def by_year(panel, horizon):
    group = panel[panel["horizon"] == horizon]
    year = group["target"].map(lambda p: p.year)
    return group.groupby(year).agg(
        n=("error", "size"),
        bias=("error", "mean"),
        mae=("error", lambda e: e.abs().mean()),
        naive_mae=("naive_error", lambda e: e.abs().mean()),
    ).rename_axis("year").reset_index()
