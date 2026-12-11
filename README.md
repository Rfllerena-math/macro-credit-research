# Consumer Credit Risk: Forecasting and Business Cycles

This project studies how US consumer loan charge-off rates relate to the
economy. It compares statistical forecasts, explores conditional economic
scenarios, and uses Morlet wavelet coherence to examine how unemployment and
charge-offs move together across time and business-cycle scales.

> **Scope:** This is an educational research project, not investment advice,
> a production credit-risk model, or an IFRS 9 expected credit loss (ECL)
> calculation. The target is an annualized aggregate charge-off rate, not an
> individual portfolio loss probability.

## Highlights

- **Forecasting:** Compare ARIMA(1,1,0) with a macro-driven ARIMAX model using
  expanding-window, one-quarter-ahead backtests.
- **Scenario analysis:** Project charge-off rates under illustrative baseline,
  adverse, and upside macroeconomic paths.
- **Wavelet analysis:** Examine unemployment and charge-off coherence by year
  and time scale, with a cone of influence to flag edge effects.
- **Reproducibility:** Run the analysis using a saved FRED snapshot or download
  current observations. Notebooks, output tables, charts, and tests are included.

## Key results

The included FRED snapshot was retrieved on **9 December 2026** and covers
1985 Q1–2026 Q3. The latest observed consumer charge-off rate was **2.62%**
in 2026 Q3.

### Forecast performance

The one-quarter-ahead backtest runs from 2000 Q1 through 2026 Q3. Errors are
percentage points of the annualized charge-off rate; lower is better.

| Period | Quarters | ARIMA MAE | ARIMAX MAE | ARIMA RMSE | ARIMAX RMSE |
|---|---:|---:|---:|---:|---:|
| All backtest | 107 | 0.199 | 0.261 | 0.308 | 0.558 |
| 2008 | 4 | 0.381 | 0.287 | 0.408 | 0.320 |
| 2007–2009 | 12 | 0.323 | 0.243 | 0.381 | 0.290 |
| 2020 | 4 | 0.177 | 1.258 | 0.243 | 2.215 |
| 2020–2021 | 8 | 0.168 | 1.027 | 0.220 | 1.744 |

ARIMA has lower error overall, while ARIMAX performs better in the
2007–2009 window and worse during 2020–2021. Stress-period samples are
small; these results do not establish future model performance.

### Conditional scenarios

The ARIMAX scenario exercise illustrates macroeconomic sensitivity; it does not
imply that ARIMAX won the backtest. The 2027 Q4 forecast is **2.597%**
baseline, **2.673%** adverse, and **2.559%** upside. Illustrative weights of
60%, 25%, and 15% produce a **2.610%** weighted rate. The paths and weights
are assumptions, not official forecasts or estimated probabilities.

![Scenario forecasts](results/scenarios.png)

### Wavelet coherence

Median coherence in the 2–8-year band is **0.484** for 1989–1993,
**0.738** for 1999–2003, **0.767** for 2007–2011, and **0.676** for
2020–2023. In this snapshot, coherence does **not** show a simple collapse
in the 2020–2023 window; the estimated relative phase shifts instead.
These results are descriptive: no wavelet significance test is performed,
and coherence does not establish causality.

![Unemployment and charge-off wavelet coherence](results/wavelet/wavelet_coherence.png)

## Data

All series are obtained from FRED; the linked pages describe the underlying
sources and definitions.

| FRED series | Description | Preparation |
|---|---|---|
| [CORCACBS](https://fred.stlouisfed.org/series/CORCACBS) | Consumer loan charge-offs, all commercial banks | Quarterly, seasonally adjusted annualized net rate |
| [DRCLACBS](https://fred.stlouisfed.org/series/DRCLACBS) | Consumer loan delinquency rate | Quarterly; descriptive diagnostics only |
| [UNRATE](https://fred.stlouisfed.org/series/UNRATE) | Unemployment rate | Monthly observations averaged by quarter |
| [GDPC1](https://fred.stlouisfed.org/series/GDPC1) | Real GDP | Quarterly annualized growth |
| [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) | Effective federal funds rate | Monthly observations averaged by quarter |

Quarterly averages require at least two observed months. Required series are
trimmed to their common complete endpoints; internal gaps are not filled.
GDP growth is calculated as `100 * ((GDP_t / GDP_(t-1))**4 - 1)`.

## Method

1. Apply ADF and KPSS tests to levels and first differences, and inspect
   the ACF and PACF of differenced charge-offs.
2. Compare a fixed ARIMA(1,1,0) with ARIMAX using lagged unemployment,
   GDP growth, and interest rates. For each backtest origin, select each
   driver lag from 1–4 quarters using training-window correlations of
   changes, then refit both models.
3. Fit ARIMAX on the full sample and construct eight-quarter scenarios.
   The baseline holds each macro driver at its latest four-quarter average.
   Adverse shocks are +3 percentage points for unemployment, −4 for GDP
   growth, and −1 for interest; upside shocks are −1, +2, and +0.5
   respectively. Shocks ramp over four quarters and then persist.
4. Compute Morlet continuous wavelet coherence between linearly detrended
   unemployment and charge-offs. Examine periods of 1–12 years, focusing on
   the 2–8-year business-cycle band. Values outside the cone of influence
   are masked.

## Getting started

Create the Conda environment from the project directory:

```sh
conda env create --prefix ./.env_f --file environment.yml
conda activate ./.env_f
```

For notebooks, select the `.env_f` Python environment as the Jupyter kernel.
To reproduce the included cached snapshot and then generate the wavelet
analysis:

```sh
python credit_forecast.py --offline
python credit_wavelet_analysis.py
```

The offline forecast requires all five CSVs in `data/fred/`. To download the
latest FRED observations instead, run `python credit_forecast.py` without
`--offline`. That updates the cache and results, so numbers may differ from
the included snapshot. No FRED API key is required.

Run the forecast and wavelet tests:

```sh
python -m unittest discover -s tests -p 'test_forecast.py' -v
python -m unittest discover -s tests -p 'test_wavelet_analysis.py' -v
```

## Project files

- [Forecast report notebook](credit_forecast_report.ipynb) and
  [forecasting script](credit_forecast.py).
- [Wavelet report notebook](credit_wavelet_report.ipynb) and
  [wavelet analysis script](credit_wavelet_analysis.py).
- [Backtest summary](results/backtest_summary.csv),
  [scenario forecasts](results/scenario_forecasts.csv), and
  [wavelet episode summary](results/wavelet/episode_summary.csv).
- [Run metadata](results/run_metadata.json) and
  [Conda environment definition](environment.yml).

## Limitations

- The backtest uses revised observations, not the data vintages and release
  calendar available at each historical forecast origin.
- Scenario forecasts are conditional point estimates, not confidence
  intervals. A one-quarter backtest does not validate the eight-quarter
  forecast horizon.
- Wavelet results depend on smoothing, time-scale selection, and edge effects.
  The analysis does not test statistical significance or establish causality.
- Historical national averages are not an individual bank's portfolio.
  IFRS 9 ECL requires exposures, default and recovery timing, staging,
  discounting, and governance that are not modeled here.
