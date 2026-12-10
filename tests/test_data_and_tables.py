import numpy as np
import pandas as pd
import pytest

from scorecard.data import load_actuals
from scorecard.evaluate import MIN_OBS, by_year, scorecard


def month(text):
    return pd.Period(text, freq="M")


def test_fx_actuals_average_each_month_and_drop_the_unfinished_one(tmp_path):
    dates = pd.to_datetime(["2020-01-10", "2020-01-20", "2020-02-03", "2020-02-20",
                            "2020-03-02"])
    pd.DataFrame({"date": dates, "value": [10.0, 20.0, 30.0, 50.0, 99.0]}).to_csv(
        tmp_path / "fx_daily.csv", index=False)
    actuals = load_actuals(tmp_path, "fx")
    assert actuals[month("2020-01")] == pytest.approx(15.0)
    assert actuals[month("2020-02")] == pytest.approx(40.0)
    assert month("2020-03") not in actuals.index  # data ends on 2 March: month unfinished


def test_inflation_actuals_are_indexed_by_month(tmp_path):
    pd.DataFrame({"date": ["2020-01-31", "2020-02-29"], "value": [2.0, 1.5]}).to_csv(
        tmp_path / "cpi_monthly.csv", index=False)
    actuals = load_actuals(tmp_path, "inflation")
    assert actuals[month("2020-02")] == 1.5


def make_panel(n, horizon):
    rng = np.random.default_rng(3)
    error = rng.normal(0, 1, n)
    return pd.DataFrame({
        "horizon": horizon,
        "target": [month("2015-01") + i for i in range(n)],
        "actual": rng.uniform(1, 5, n),
        "forecast": rng.uniform(1, 5, n),
        "error": error,
        "naive_error": 2 * error,
    })


def test_scorecard_skips_horizons_with_too_few_observations():
    panel = pd.concat([make_panel(MIN_OBS, 0), make_panel(MIN_OBS - 1, 1)])
    table = scorecard(panel)
    assert list(table["horizon"]) == [0]
    assert table.loc[0, "rmse_ratio"] == pytest.approx(0.5)


def test_scorecard_only_reports_mincer_zarnowitz_for_levels():
    panel = make_panel(MIN_OBS, 0)
    assert "mz_p" in scorecard(panel, levels=True).columns
    assert "mz_p" not in scorecard(panel, levels=False).columns


def test_by_year_groups_one_horizon_by_target_year():
    panel = make_panel(24, 3)
    panel.loc[:11, "error"] = [1.0, -1.0] * 6
    panel.loc[:11, "naive_error"] = 3.0
    table = by_year(pd.concat([panel, make_panel(24, 0)]), horizon=3)
    first = table[table["year"] == 2015].iloc[0]
    assert list(table["year"]) == [2015, 2016]
    assert first["n"] == 12
    assert first["mae"] == pytest.approx(1.0)
    assert first["bias"] == pytest.approx(0.0)
    assert first["naive_mae"] == pytest.approx(3.0)
