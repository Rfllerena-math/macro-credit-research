"""Quarterly FRED charge-off forecasting and illustrative macro scenarios."""

from __future__ import annotations

import argparse
import io
import json
import warnings
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning


SERIES = {
    "chargeoff": "CORCACBS",
    "delinquency": "DRCLACBS",
    "unemployment": "UNRATE",
    "gdp": "GDPC1",
    "interest": "FEDFUNDS",
}
MACRO = ["unemployment", "gdp_growth", "interest"]
WEIGHTS = {"baseline": 0.60, "adverse": 0.25, "upside": 0.15}
SHOCKS = {
    "baseline": {"unemployment": 0.0, "gdp_growth": 0.0, "interest": 0.0},
    "adverse": {"unemployment": 3.0, "gdp_growth": -4.0, "interest": -1.0},
    "upside": {"unemployment": -1.0, "gdp_growth": 2.0, "interest": 0.5},
}
MAX_LAG = 4
ORDER = (1, 1, 0)


def fetch_series(series_id: str, cache_dir: Path, offline: bool) -> pd.Series:
    """Fetch and validate one dated FRED series.

    Args:
        series_id: FRED series identifier.
        cache_dir: Directory containing or receiving the series CSV cache.
        offline: Read only from the cache when true; otherwise download and cache
            the current FRED vintage.

    Returns:
        A sorted, non-missing Series indexed by observation date.

    Raises:
        FileNotFoundError: Offline mode is requested but the cache file is absent.
        ValueError: The parsed series is empty, duplicated, or unordered.
    """
    path = cache_dir / f"{series_id}.csv"
    if offline:
        content = path.read_bytes()
    else:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        with urlopen(url, timeout=60) as response:
            content = response.read()
        # Parse before overwriting a usable cache.
        pd.read_csv(io.BytesIO(content), usecols=["observation_date", series_id])
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    frame = pd.read_csv(
        io.BytesIO(content), usecols=["observation_date", series_id], na_values=["."]
    )
    dates = pd.to_datetime(frame["observation_date"], errors="raise")
    values = pd.to_numeric(frame[series_id], errors="raise")
    result = pd.Series(values.to_numpy(), index=dates, name=series_id).dropna()
    if result.empty or result.index.has_duplicates or not result.index.is_monotonic_increasing:
        raise ValueError(f"{series_id}: empty, duplicate, or unordered observations")
    return result


def quarterly(series: pd.Series, monthly: bool) -> pd.Series:
    """Convert observations to quarterly frequency without filling missing data.

    Args:
        series: Dated numeric observations.
        monthly: If true, average each quarter with at least two monthly values;
            otherwise require at most one observation in each quarter.

    Returns:
        A quarterly-frequency Series, with missing quarters left missing.

    Raises:
        ValueError: A non-monthly input contains multiple observations in a quarter.
    """
    periods = pd.DatetimeIndex(series.index).to_period("Q")
    grouped = series.groupby(periods)
    if monthly:
        result = grouped.mean().where(grouped.count() >= 2)
    else:
        if (grouped.count() > 1).any():
            raise ValueError(f"{series.name}: more than one observation per quarter")
        result = grouped.first()
    return result.asfreq("Q")


def load_data(cache_dir: Path, offline: bool = False) -> pd.DataFrame:
    """Load, transform, and validate the charge-off and macroeconomic series.

    Args:
        cache_dir: FRED CSV cache directory.
        offline: Use cached files only when true.

    Returns:
        Quarterly data including charge-offs, macro predictors, GDP growth,
        and monthly observation counts.

    Raises:
        ValueError: No complete quarters exist or required inputs have an
            interior gap after trimming to common endpoints.
    """
    raw = {name: fetch_series(code, cache_dir, offline) for name, code in SERIES.items()}
    data = pd.DataFrame(
        {
            "chargeoff": quarterly(raw["chargeoff"], False),
            "delinquency": quarterly(raw["delinquency"], False),
            "unemployment": quarterly(raw["unemployment"], True),
            "gdp": quarterly(raw["gdp"], False),
            "interest": quarterly(raw["interest"], True),
        }
    ).sort_index()
    data["gdp_growth"] = 100 * ((data["gdp"] / data["gdp"].shift(1)) ** 4 - 1)
    for name in ["unemployment", "interest"]:
        months = pd.DatetimeIndex(raw[name].index).to_period("Q")
        data[f"{name}_months"] = raw[name].groupby(months).count()
    data = data.loc["1985Q1":]
    required = ["chargeoff", *MACRO]
    # Trim only the ends; silently filling an interior missing value would leak or distort data.
    complete = data[required].notna().all(axis=1)
    if not complete.any():
        raise ValueError("No complete quarters across the target and macro series")
    data = data.loc[complete[complete].index[0] : complete[complete].index[-1]]
    if data[required].isna().any().any():
        raise ValueError("Interior missing required observations; inspect the cached FRED data")
    return data


def select_lags(train: pd.DataFrame) -> dict[str, int]:
    """Choose each macro driver's lag by correlation of quarterly changes.

    Args:
        train: Training-window data containing charge-offs and all macro drivers.

    Returns:
        A mapping from each macro driver to its selected lag, between one and
        ``MAX_LAG`` quarters. Ties select the shorter lag.

    Raises:
        ValueError: No valid lag correlation can be calculated for a driver.
    """
    target_change = train["chargeoff"].diff()
    selected = {}
    for driver in MACRO:
        scores = {
            lag: target_change.corr(train[driver].diff().shift(lag))
            for lag in range(1, MAX_LAG + 1)
        }
        valid = {lag: abs(score) for lag, score in scores.items() if pd.notna(score)}
        if not valid:
            raise ValueError(f"No valid lag correlations for {driver}")
        selected[driver] = max(valid, key=lambda lag: valid[lag])
    return selected


def lagged_macro(data: pd.DataFrame, lags: dict[str, int]) -> pd.DataFrame:
    """Shift each macro driver by its selected number of quarters.

    Args:
        data: DataFrame containing the columns listed in ``MACRO``.
        lags: Mapping from macro driver name to its positive quarter lag.

    Returns:
        A DataFrame of lagged macro predictors with the same index as ``data``.
    """
    return pd.DataFrame({name: data[name].shift(lags[name]) for name in MACRO})


def fit_model(y: pd.Series, exog: pd.DataFrame | None = None):
    """Fit the configured ARIMA model, optionally with exogenous predictors.

    Args:
        y: Target time series.
        exog: Optional predictor DataFrame aligned to ``y``.

    Returns:
        The fitted statsmodels ARIMA result.

    Notes:
        If the default optimizer raises a convergence warning, retries with
        Powell; errors from the retry are allowed to propagate.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        model = ARIMA(y, exog=exog, order=ORDER)
        try:
            return model.fit(method_kwargs={"maxiter": 500})
        except ConvergenceWarning:
            warnings.warn(
                f"Optimizer failed through {y.index[-1]}; retrying with Powell.",
                RuntimeWarning,
            )
            return model.fit(method_kwargs={"method": "powell", "maxiter": 500, "disp": 0})


def backtest(data: pd.DataFrame, start: str = "2000Q1", min_train: int = 40) -> pd.DataFrame:
    """Generate expanding-origin, one-quarter-ahead ARIMA and ARIMAX forecasts.

    Args:
        data: Quarterly target and macro-driver data.
        start: First forecast quarter to include.
        min_train: Minimum number of initial observations before forecasting.

    Returns:
        A DataFrame indexed by forecast quarter, containing actual values,
        both model forecasts, and the macro lags selected at each origin.

    Raises:
        ValueError: The input has insufficient data for any requested forecast.

    Notes:
        Lag selection and both model fits are repeated using only data available
        before each forecast origin.
    """
    rows = []
    for i in range(min_train + MAX_LAG, len(data)):
        if data.index[i] < pd.Period(start, freq="Q"):
            continue
        train = data.iloc[:i]
        lags = select_lags(train)
        x = lagged_macro(data.iloc[: i + 1], lags)
        train_x = x.iloc[:i].dropna()
        y = train.loc[train_x.index, "chargeoff"]
        baseline = fit_model(y)
        macro = fit_model(y, train_x)
        pred_base = float(baseline.forecast(steps=1).iloc[0])
        pred_macro = float(macro.forecast(steps=1, exog=x.iloc[[i]]).iloc[0])
        rows.append(
            {
                "quarter": str(data.index[i]),
                "actual": data["chargeoff"].iloc[i],
                "arima": pred_base,
                "arimax": pred_macro,
                **{f"lag_{k}": v for k, v in lags.items()},
            }
        )
    if not rows:
        raise ValueError("Insufficient data for the requested backtest")
    return pd.DataFrame(rows).set_index("quarter")


def error_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize forecast errors over the full sample and stress periods.

    Args:
        predictions: Backtest output with ``actual``, ``arima``, and ``arimax``
            columns and quarter-string index.

    Returns:
        One row per period and model with sample count, MAE, RMSE, and bias.
        Error metrics are expressed in percentage points.
    """
    periods = {
        "all": predictions,
        "2008": predictions.loc[predictions.index.str.startswith("2008")],
        "2007-2009": predictions.loc[(predictions.index >= "2007Q1") & (predictions.index <= "2009Q4")],
        "2020": predictions.loc[predictions.index.str.startswith("2020")],
        "2020-2021": predictions.loc[(predictions.index >= "2020Q1") & (predictions.index <= "2021Q4")],
    }
    rows = []
    for period, frame in periods.items():
        for model in ["arima", "arimax"]:
            errors = frame[model] - frame["actual"]
            rows.append(
                {
                    "period": period,
                    "model": model,
                    "n": len(errors),
                    "mae_pp": errors.abs().mean(),
                    "rmse_pp": np.sqrt((errors**2).mean()),
                    "bias_pp": errors.mean(),
                }
            )
    return pd.DataFrame(rows)


def scenario_paths(data: pd.DataFrame, horizon: int) -> dict[str, pd.DataFrame]:
    """Build future macro-driver paths for the configured scenarios.

    Args:
        data: Historical quarterly data containing all macro drivers.
        horizon: Number of future quarters to generate.

    Returns:
        A mapping from scenario name to a future-quarter macro DataFrame.
        Shocks ramp over the first four quarters and then remain constant.

    Raises:
        ValueError: ``horizon`` is less than one.
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be positive")
    index = pd.period_range(data.index[-1] + 1, periods=horizon, freq="Q")
    anchor = data[MACRO].tail(4).mean()
    paths = {}
    for scenario, shocks in SHOCKS.items():
        path = pd.DataFrame(index=index)
        ramp = np.minimum(np.arange(1, horizon + 1) / 4, 1)
        for driver in MACRO:
            path[driver] = anchor[driver] + ramp * shocks[driver]
        path["unemployment"] = path["unemployment"].clip(lower=0, upper=100)
        path["interest"] = path["interest"].clip(lower=0)
        paths[scenario] = path
    return paths


def forecast_scenarios(data: pd.DataFrame, horizon: int = 8) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Fit full-sample ARIMAX and forecast each configured macro scenario.

    Args:
        data: Historical quarterly target and macro-driver data.
        horizon: Number of future quarters to forecast.

    Returns:
        A tuple of scenario forecasts (including the probability-weighted
        column), stacked macro paths, and selected full-sample driver lags.

    Raises:
        ValueError: Scenario weights are invalid or a future lagged predictor
            is missing.
    """
    if set(WEIGHTS) != set(SHOCKS) or any(w < 0 for w in WEIGHTS.values()) or not np.isclose(sum(WEIGHTS.values()), 1):
        raise ValueError("Scenario probabilities must be nonnegative and sum to one")
    lags = select_lags(data)
    x = lagged_macro(data, lags).dropna()
    model = fit_model(data.loc[x.index, "chargeoff"], x)
    predictions = {}
    paths = scenario_paths(data, horizon)
    for scenario, path in paths.items():
        combined = pd.concat([data[MACRO], path])
        future_x = lagged_macro(combined, lags).loc[path.index]
        if future_x.isna().any().any():
            raise ValueError(f"Missing scenario inputs for {scenario}")
        predictions[scenario] = np.asarray(model.forecast(steps=horizon, exog=future_x))
    forecasts = pd.DataFrame(predictions, index=next(iter(paths.values())).index)
    forecasts["weighted"] = sum(forecasts[name] * weight for name, weight in WEIGHTS.items())
    macro_paths = pd.concat(paths, names=["scenario", "quarter"])
    return forecasts, macro_paths, lags


def diagnostics(data: pd.DataFrame, output: Path) -> None:
    """Write stationarity and charge-off autocorrelation diagnostics.

    Args:
        data: Quarterly data containing charge-offs, delinquency, and macro
            variables.
        output: Existing directory in which diagnostic CSV and PNG files are
            written.

    Side Effects:
        Writes ``stationarity.csv``, ``chargeoff_acf_pacf.csv``, and
        ``acf_pacf.png`` beneath ``output``.
    """
    rows = []
    for name in ["chargeoff", "delinquency", *MACRO]:
        for transformation in ["level", "difference"]:
            values = data[name].dropna()
            if transformation == "difference":
                values = values.diff().dropna()
            adf = adfuller(values, autolag="AIC")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", InterpolationWarning)
                kp = kpss(values, regression="c", nlags="auto")
            rows.append(
                {
                    "series": name,
                    "transformation": transformation,
                    "n": len(values),
                    "adf_stat": adf[0],
                    "adf_p": adf[1],
                    "kpss_stat": kp[0],
                    "kpss_p": kp[1],
                    "kpss_p_is_bound": bool(caught),
                }
            )
    pd.DataFrame(rows).to_csv(output / "stationarity.csv", index=False)
    diff = data["chargeoff"].diff().dropna()
    pd.DataFrame({"lag": np.arange(13), "acf": acf(diff, nlags=12), "pacf": pacf(diff, nlags=12, method="ywm")}).to_csv(output / "chargeoff_acf_pacf.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    plot_acf(diff, lags=12, ax=axes[0])
    plot_pacf(diff, lags=12, method="ywm", ax=axes[1])
    fig.suptitle("Quarterly change in consumer charge-off rate")
    fig.savefig(output / "acf_pacf.png", dpi=150)
    plt.close(fig)


def charts(data: pd.DataFrame, predictions: pd.DataFrame, forecasts: pd.DataFrame, output: Path) -> None:
    """Save historical/backtest and scenario forecast plots.

    Args:
        data: Historical quarterly rates.
        predictions: Actual and one-quarter-ahead backtest predictions.
        forecasts: Future scenario forecasts.
        output: Existing directory in which chart PNG files are written.

    Side Effects:
        Writes ``history_backtest.png`` and ``scenarios.png`` beneath
        ``output``.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    dates = pd.PeriodIndex(data.index, freq="Q").to_timestamp()
    axes[0].plot(dates, data["chargeoff"], label="Charge-off rate")
    axes[0].plot(dates, data["delinquency"], label="Delinquency rate", alpha=0.8)
    axes[0].set_ylabel("Percent")
    axes[0].set_title("US consumer loans: historical rates")
    axes[0].legend()
    x = pd.PeriodIndex(predictions.index, freq="Q").to_timestamp()
    for column in ["actual", "arima", "arimax"]:
        axes[1].plot(x, predictions[column], label=column.upper(), linewidth=1)
    axes[1].set_title("Expanding-window one-quarter-ahead backtest")
    axes[1].set_ylabel("Annualized charge-off rate (%)")
    axes[1].legend()
    fig.savefig(output / "history_backtest.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for column in forecasts.columns:
        ax.plot(pd.PeriodIndex(forecasts.index, freq="Q").to_timestamp(), forecasts[column], marker="o", label=column.title())
    ax.set_ylabel("Annualized charge-off rate (%)")
    ax.set_title("Illustrative conditional scenario forecasts")
    ax.legend()
    fig.savefig(output / "scenarios.png", dpi=150)
    plt.close(fig)


def run(output: Path, cache: Path, offline: bool, horizon: int, start: str) -> None:
    """Run the full data, diagnostics, backtest, and scenario workflow.

    Args:
        output: Directory for CSV results, charts, and run metadata.
        cache: Directory for cached FRED series.
        offline: Use cached series only when true.
        horizon: Number of future quarters in the scenario forecasts.
        start: First quarter included in the backtest.

    Side Effects:
        Creates the output directory, writes all analysis artifacts and run
        metadata, and prints metadata, error summaries, and scenario forecasts.
    """
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(cache, offline)
    data.to_csv(output / "quarterly_data.csv", index_label="quarter")
    diagnostics(data, output)
    predictions = backtest(data, start)
    predictions.to_csv(output / "backtest_predictions.csv")
    summary = error_summary(predictions)
    summary.to_csv(output / "backtest_summary.csv", index=False)
    forecasts, paths, lags = forecast_scenarios(data, horizon)
    forecasts.to_csv(output / "scenario_forecasts.csv", index_label="quarter")
    paths.to_csv(output / "scenario_macro_paths.csv")
    charts(data, predictions, forecasts, output)
    metadata = {
        "first_quarter": str(data.index[0]),
        "last_quarter": str(data.index[-1]),
        "backtest_start": str(predictions.index[0]),
        "backtest_end": str(predictions.index[-1]),
        "selected_full_sample_lags": lags,
        "scenario_probabilities": WEIGHTS,
        "model_order": list(ORDER),
        "data_mode": "cached current-vintage files" if offline else "downloaded current vintage",
        "run_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print("\nBacktest errors (percentage points):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nScenario forecasts (annualized charge-off rate, %):")
    print(forecasts.to_string(float_format=lambda x: f"{x:.3f}"))
    if (forecasts < 0).any().any():
        print("\nWARNING: Negative forecast(s) are shown without clipping; review model and scenarios.")


def main() -> None:
    """Parse command-line options and run the complete analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("data/fred"))
    parser.add_argument("--offline", action="store_true", help="use cached FRED CSVs without downloading")
    parser.add_argument("--horizon", type=int, default=8, help="forecast quarters (default: 8)")
    parser.add_argument("--backtest-start", default="2000Q1")
    args = parser.parse_args()
    run(args.output, args.cache, args.offline, args.horizon, args.backtest_start)


if __name__ == "__main__":
    main()
