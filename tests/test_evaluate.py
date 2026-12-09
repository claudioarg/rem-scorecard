import numpy as np
import pandas as pd
import pytest

from scorecard.evaluate import build_panel, diebold_mariano, hac_mean, mincer_zarnowitz


def month(text):
    return pd.Period(text, freq="M")


def sample_panel(relative=False):
    forecasts = pd.DataFrame({"survey": [month("2020-03")], "target": [month("2020-05")],
                              "forecast": [2.0]})
    actuals = pd.Series({month("2020-02"): 4.0, month("2020-03"): 99.0, month("2020-05"): 5.0})
    return build_panel(forecasts, actuals, relative=relative)


def test_benchmark_only_uses_what_was_published_when_the_survey_closed():
    row = sample_panel().iloc[0]
    assert row["horizon"] == 2
    assert row["naive"] == 4.0  # February, not March: March CPI was not out yet


def test_exchange_rate_benchmark_can_use_the_survey_month():
    forecasts = pd.DataFrame({"survey": [month("2020-03")], "target": [month("2020-04")],
                              "forecast": [60.0]})
    actuals = pd.Series({month("2020-02"): 61.0, month("2020-03"): 63.0, month("2020-04"): 66.0})
    assert build_panel(forecasts, actuals, naive_lag=0).iloc[0]["naive"] == 63.0


def test_positive_error_means_the_forecast_was_too_low():
    assert sample_panel().iloc[0]["error"] == pytest.approx(3.0)
    assert sample_panel(relative=True).iloc[0]["error"] == pytest.approx(60.0)


def test_forecasts_without_an_outcome_are_dropped():
    forecasts = pd.DataFrame({"survey": [month("2020-03")], "target": [month("2030-01")],
                              "forecast": [2.0]})
    assert build_panel(forecasts, pd.Series({month("2020-02"): 1.0})).empty


def test_mincer_zarnowitz_recovers_a_known_relation():
    rng = np.random.default_rng(0)
    forecast = rng.uniform(1, 10, 400)
    alpha, beta, p = mincer_zarnowitz(forecast + rng.normal(0, 0.1, 400), forecast, lags=2)
    assert alpha == pytest.approx(0, abs=0.05) and beta == pytest.approx(1, abs=0.01)
    _, beta, p = mincer_zarnowitz(2 * forecast + rng.normal(0, 0.1, 400), forecast, lags=2)
    assert beta == pytest.approx(2, abs=0.01) and p < 0.01


def test_bias_is_detected():
    bias, p = hac_mean(np.random.default_rng(1).normal(1.0, 0.5, 100), lags=2)
    assert bias == pytest.approx(1.0, abs=0.15) and p < 0.01


def test_diebold_mariano_separates_a_better_forecast_from_an_equal_one():
    rng = np.random.default_rng(2)
    good, bad = rng.normal(0, 1, 200), rng.normal(0, 3, 200)
    assert diebold_mariano(good, bad, horizon=3) < 0.01
    assert diebold_mariano(good, rng.normal(0, 1, 200), horizon=3) > 0.05
