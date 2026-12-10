# Macro-driven consumer credit loss forecast

This project estimates how the US commercial-bank consumer loan charge-off rate
moves with the economy, compares two forecasting models, and illustrates a
probability-weighted forecast under three economic scenarios. It is an
educational demonstration of the forward-looking *idea* behind IFRS 9, **not an
IFRS 9 expected credit loss calculation or a model ready for bank use**.

## What the results say

In the included FRED snapshot, the latest observed charge-off rate was **2.62%**
in 2026 Q3. The rate is a seasonally adjusted, **annualized net charge-off
rate**, not a quarterly loss probability. The models were tested one quarter
at a time from 2000 Q1 through 2026 Q3, using an expanding history.

| Forecast period | Quarters | ARIMA MAE | ARIMAX MAE | ARIMA RMSE | ARIMAX RMSE |
|---|---:|---:|---:|---:|---:|
| All backtest | 107 | 0.199 | 0.261 | 0.308 | 0.558 |
| 2008 | 4 | 0.381 | 0.287 | 0.408 | 0.320 |
| 2007-2009 | 12 | 0.323 | 0.243 | 0.381 | 0.290 |
| 2020 | 4 | 0.177 | 1.258 | 0.243 | 2.215 |
| 2020-2021 | 8 | 0.168 | 1.027 | 0.220 | 1.744 |

Errors are in **percentage points** of the annualized rate; lower is better.
MAE is the average size of the misses; RMSE penalizes large misses more
heavily. The macro model helped in the financial-crisis window but was worse
overall and especially around the pandemic: for example, it forecast 6.36% for
2020 Q3 versus 1.96% observed. The simple model is therefore the stronger
one-quarter baseline in this snapshot. These are small stress-period samples,
and results do not prove that the macro model will generalize.

The scenario exercise deliberately uses ARIMAX to expose macro sensitivity,
**not** because it won the backtest. The forecast for 2027 Q4 is 2.597% in the
baseline, 2.673% adverse and 2.559% upside. With illustrative probabilities of
60%, 25% and 15%, the weighted result is **2.610%**, about **0.013 percentage
points** above baseline. These paths and weights are assumptions, not official
forecasts. First-quarter scenario forecasts coincide because selected macro
lags mean that quarter depends on already-observed inputs.

![Scenario forecast](results/scenarios.png)

Results and the snapshot are included so the figures can be reproduced
offline. The snapshot was retrieved on 2026-12-09; rerunning with fresh data can
change the numbers. See [backtest errors](results/backtest_summary.csv),
[quarterly forecasts](results/scenario_forecasts.csv), and
[run metadata](results/run_metadata.json).

## Run it

Conda and internet access are required for the initial environment setup and
FRED download. No FRED API key is needed. From the project directory, create
the single shared environment for scripts, notebooks, and the agent:

```sh
conda env create --prefix ./.env_f --file environment.yml
conda activate ./.env_f
python credit_forecast.py
python -m unittest discover -s tests -v
```

For notebooks, select the `.env_f` Python environment as the Jupyter kernel.

By default the program downloads the latest available FRED data, overwrites
the per-series CSV cache in `data/fred/`, and writes outputs to `results/`.
To reproduce the included snapshot without downloading:

```sh
python credit_forecast.py --offline
```

Optional arguments include `--horizon 8`, `--backtest-start 2000Q1`,
`--cache data/fred`, and `--output results`. The analysis fails visibly on
download errors, missing required interior quarters, or unsuccessful model
convergence. If the default optimizer fails, it reports a retry with Powell;
if that also fails, it stops. An offline run requires all five cached files.
The included run used Python 3.9, pandas 2.3.3, numpy 2.0.2 and statsmodels
0.14.6. The shared environment and dependency ranges are defined in
[environment.yml](environment.yml).

## Wavelet coherence companion

The separate [wavelet report notebook](credit_wavelet_report.ipynb) and
[analysis script](credit_wavelet_analysis.py) use a Morlet continuous wavelet
transform to examine the time-varying coherence and phase of quarterly
unemployment and consumer charge-offs. From the project root, run:

```sh
python credit_wavelet_analysis.py
```

The script reads `results/quarterly_data.csv` and writes the coherence/phase
grid, cone-of-influence boundary, episode summary, and heatmap to
`results/wavelet/`. It requires no network access. The saved snapshot shows
strong 2–8-year coherence in the 2001 and 2008 windows and more moderate
coherence around 1991. It does **not** show a collapse in coherence during
2020–2023; instead, the estimated phase shifts. These are descriptive
estimates, not a significance test or evidence of causation.

## Local LangGraph research agent

The CLI research agent runs the existing forecast and wavelet analyses in an
isolated timestamped directory. A local Ollama model uses LangGraph to inspect
the evidence through read-only tools; the Markdown brief and its numerical
findings are rendered deterministically from the saved analysis files. The
model does not download data, execute code, or make trades.

Activate the shared Conda environment and make sure Ollama is running with a
model already installed:

```sh
conda activate ./.env_f
ollama pull gpt-oss:20b
python credit_research_agent.py
```

By default the agent fetches a fresh FRED vintage, saves run-specific data and
analysis outputs under `results/agent_runs/`, and writes a Markdown brief in
that run's directory. It defaults to `gpt-oss:20b`; `--model ministral-3:14b`
selects the installed alternative. Use `--offline` to use the cached FRED
files in `data/fred/`. This remains an educational, descriptive analysis—not
investment advice, a production credit model, or an IFRS 9 ECL calculation.

To ask the local model for a Python code proposal:

```sh
python credit_research_agent.py \
  --code-request "Propose a function to plot quarterly forecast errors" \
  --code-context credit_forecast.py
```

The context can be `credit_forecast.py`, `credit_wavelet_analysis.py`, or
`credit_research_agent.py`. This separate mode reads the selected source and
writes a Markdown proposal under `results/agent_runs/`; it does not fetch FRED
data, modify source files, or execute the proposed code. Review and test the
proposal yourself before using it.

## Data and method

| FRED series | Description | Preparation |
|---|---|---|
| [CORCACBS](https://fred.stlouisfed.org/series/CORCACBS) | Consumer loan charge-offs, all commercial banks | Quarterly, seasonally adjusted annualized net rate |
| [DRCLACBS](https://fred.stlouisfed.org/series/DRCLACBS) | Consumer loan delinquency rate | Quarterly end-of-period rate; descriptive diagnostics only |
| [UNRATE](https://fred.stlouisfed.org/series/UNRATE) | Unemployment rate | Monthly observations averaged by quarter |
| [GDPC1](https://fred.stlouisfed.org/series/GDPC1) | Real GDP | Quarterly annualized growth: `100 * ((GDP_t / GDP_(t-1))^4 - 1)` |
| [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) | Effective federal funds rate | Monthly observations averaged by quarter |

Data are sourced via FRED from the Federal Reserve Board, Bureau of Labor
Statistics and Bureau of Economic Analysis; follow the links for individual
series definitions and source citations. Charge-offs start in 1985; the
delinquency series starts in 1987. A quarterly average needs at least two
observed months, without imputation; the number of months is saved in
`quarterly_data.csv`. In this snapshot October 2025 unemployment is missing,
so that quarter is the mean of November and December only. Fewer than two
months makes the quarter missing. Required series are trimmed to their common
endpoints, and gaps inside that interval cause an error.

The workflow:

1. Apply ADF and KPSS tests to levels and first differences, and produce the
   ACF and PACF of differenced charge-offs. ADF tests a unit-root null; KPSS
   tests a stationarity null. Their results can disagree and are not proof
   of stability. KPSS values at its table boundaries are flagged in the CSV.
   In this snapshot, level ADF/KPSS p-values for delinquency are 0.210/0.01,
   versus <0.001/0.10 for its difference; interest shows a similar
   level-versus-difference pattern. The level charge-off tests do not require
   differencing at the 5% level here; the first difference is a fixed,
   deliberately simple modeling choice, not an automatically selected result.
2. Compare a fixed ARIMA(1,1,0) baseline with regression on lagged unemployment,
   GDP growth and interest rates with ARIMA(1,1,0) errors (ARIMAX). The
   integrated error specification operates on changes in the residual
   relationship; driver levels are passed as exogenous inputs. No claim of
   causation or cointegration is made. Delinquency is shown for context, not
   included as a predictor, because a future delinquency path is not modeled.
3. At each expanding-window forecast origin, pick one lag from 1-4 quarters
   for each macro driver, using the largest absolute training-window
   correlation between the change in charge-offs and the lagged change in
   that driver; ties choose the shorter lag. Refit both models on the same
   available training quarters. All lag selection and fitting are repeated
   inside each origin. This is a simple heuristic, not exhaustive model
   selection. The fixed ARIMA order was not optimized on the backtest.
4. Fit ARIMAX to all available history and project eight quarters. The baseline
   holds each macro driver at its latest four-quarter average. Relative to
   that baseline, adverse unemployment rises by 3 percentage points, GDP
   growth falls by 4, and interest rates fall by 1; upside changes are -1,
   +2, and +0.5 points respectively. Shocks ramp linearly over the first four
   forecast quarters, then persist. Unemployment is bounded to 0-100% and
   interest to nonnegative values. The model uses the lagged scenario inputs;
   the output records both macro paths and individual/weighted forecasts.

## Files and limitations

- [Historical rates and backtest](results/history_backtest.png),
  [ACF/PACF](results/acf_pacf.png) and
  [stationarity tests](results/stationarity.csv).
- [Backtest predictions and origin-specific lags](results/backtest_predictions.csv),
  [forecast macro paths](results/scenario_macro_paths.csv), and
  [quarterly data](results/quarterly_data.csv).
- The backtest uses **today's revised observations**, not the vintages and
  release calendar actually available at each origin. A one-quarter lag does
  not guarantee a macro release was available at forecast time. It is an
  illustrative pseudo-out-of-sample test, not a real-time simulation.
- Historical national averages are not an individual bank's portfolio.
  Products, underwriting, recoveries, policy and the economy change. Lag
  selection can overfit, shocks may be outside the historical range, and
  linear forecasts are not constrained to be positive. Negative scenario
  forecasts are explicitly warned about and are not clipped.
- Scenarios are conditional point forecasts, not confidence intervals. The
  one-quarter backtest does not validate the eight-quarter scenario horizon.
  No probabilities are estimated, no uncertainty bands are supplied, and the
  simple paths are not internally consistent macroeconomic forecasts.
- Actual IFRS 9 ECL requires exposure profiles, default and recovery timing,
  staging, 12-month or lifetime horizons, discounting, and governance over
  forward-looking scenarios and weights. An annualized aggregate charge-off
  rate cannot be directly added across quarters or treated as an ECL amount.
