import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import credit_forecast as cf


def sample_data(n=60):
    index = pd.period_range("1990Q1", periods=n, freq="Q")
    t = np.arange(n)
    return pd.DataFrame(
        {
            "chargeoff": 2 + np.sin(t / 4) + t * 0.01,
            "unemployment": 5 + np.cos(t / 7),
            "gdp_growth": 2 + np.sin(t / 3),
            "interest": 3 + np.cos(t / 5),
        },
        index=index,
    )


class ForecastTests(unittest.TestCase):
    def test_quarterly_months_do_not_fill_missing_data(self):
        dates = pd.to_datetime(["2020-01-01", "2020-03-01", "2020-04-01"])
        result = cf.quarterly(pd.Series([2.0, 4.0, 8.0], index=dates), monthly=True)
        self.assertEqual(result.loc["2020Q1"], 3.0)
        self.assertTrue(pd.isna(result.loc["2020Q2"]))

    def test_macro_lags_use_only_earlier_quarters(self):
        data = sample_data(10)
        lags = {"unemployment": 1, "gdp_growth": 2, "interest": 4}
        x = cf.lagged_macro(data, lags)
        for driver, lag in lags.items():
            self.assertEqual(x[driver].iloc[-1], data[driver].iloc[-1 - lag])

    def test_backtest_is_not_affected_by_future_data(self):
        class FakeModel:
            def __init__(self, y):
                self.last = y.iloc[-1]

            def forecast(self, steps, exog=None):
                return pd.Series([self.last])

        data = sample_data(55)
        changed = data.copy()
        changed.iloc[-3:, :] += 1000
        with patch.object(cf, "fit_model", side_effect=lambda y, exog=None: FakeModel(y)):
            before = cf.backtest(data, start="2000Q1")
            after = cf.backtest(changed, start="2000Q1")
        pd.testing.assert_frame_equal(before.iloc[:-3], after.iloc[:-3])

    def test_scenario_lag_and_probability_weighting(self):
        captured = []

        class FakeModel:
            def forecast(self, steps, exog):
                captured.append(exog.copy())
                return pd.Series(exog["unemployment"].to_numpy())

        data = sample_data()
        lags = {"unemployment": 1, "gdp_growth": 2, "interest": 4}
        with patch.object(cf, "select_lags", return_value=lags), patch.object(
            cf, "fit_model", return_value=FakeModel()
        ):
            forecasts, paths, _ = cf.forecast_scenarios(data, horizon=5)
        for exog in captured:
            for name, lag in lags.items():
                np.testing.assert_allclose(exog[name].iloc[:lag], data[name].iloc[-lag:])
        expected = sum(forecasts[name] * weight for name, weight in cf.WEIGHTS.items())
        np.testing.assert_allclose(forecasts["weighted"], expected)
        self.assertGreater(paths.loc[("adverse", paths.index.levels[1][3]), "unemployment"], paths.loc[("baseline", paths.index.levels[1][3]), "unemployment"])
        self.assertEqual(forecasts["baseline"].iloc[0], forecasts["adverse"].iloc[0])

    def test_bad_scenario_weights_and_horizon_fail(self):
        data = sample_data()
        with patch.dict(cf.WEIGHTS, {"baseline": 0.9}):
            with self.assertRaisesRegex(ValueError, "probabilities"):
                cf.forecast_scenarios(data)
        with self.assertRaisesRegex(ValueError, "positive"):
            cf.scenario_paths(data, 0)


if __name__ == "__main__":
    unittest.main()
