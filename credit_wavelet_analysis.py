"""Morlet wavelet-coherence analysis of unemployment and charge-offs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend, fftconvolve


EPISODES = {
    "1991 recession": ("1989Q1", "1993Q4"),
    "2001 recession": ("1999Q1", "2003Q4"),
    "Global financial crisis": ("2007Q1", "2011Q4"),
    "COVID-19 shock": ("2020Q1", "2023Q4"),
}


def load_quarterly_data(path: Path) -> pd.DataFrame:
    """Load complete quarterly charge-off and unemployment observations.

    Args:
        path: CSV file containing ``quarter``, ``chargeoff``, and
            ``unemployment`` columns.

    Returns:
        A DataFrame indexed by a continuous quarterly PeriodIndex.

    Raises:
        ValueError: Required columns or complete, continuous quarterly
            observations are absent.
    """
    data = pd.read_csv(path)
    required = {"quarter", "chargeoff", "unemployment"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Quarterly data is missing columns: {sorted(missing)}")
    data["quarter"] = pd.PeriodIndex(data["quarter"], freq="Q")
    data = data.set_index("quarter").sort_index()
    if data.empty or data[["chargeoff", "unemployment"]].isna().any().any():
        raise ValueError("Quarterly charge-off and unemployment data must be complete")
    expected = pd.period_range(data.index[0], data.index[-1], freq="Q")
    if not data.index.equals(expected):
        raise ValueError("Quarterly data must have a continuous, unique index")
    return data[["chargeoff", "unemployment"]].astype(float)


def morlet_cwt(
    values: np.ndarray,
    periods_quarters: np.ndarray,
    omega0: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a complex Morlet continuous wavelet transform.

    Args:
        values: One-dimensional, evenly sampled input series.
        periods_quarters: Positive Fourier periods, measured in samples/quarters.
        omega0: Central angular frequency of the Morlet wavelet.

    Returns:
        A tuple containing complex coefficients (period by time) and the
        equivalent Morlet scales in sample units.

    Raises:
        ValueError: Inputs are not finite one-dimensional observations, periods
            are nonpositive, or ``omega0`` is nonpositive.
    """
    values = np.asarray(values, dtype=float)
    periods_quarters = np.asarray(periods_quarters, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite one-dimensional series")
    if (
        periods_quarters.ndim != 1
        or not np.isfinite(periods_quarters).all()
        or (periods_quarters <= 0).any()
    ):
        raise ValueError("periods_quarters must contain only positive finite periods")
    if not np.isfinite(omega0) or omega0 <= 0:
        raise ValueError("omega0 must be a positive finite number")

    fourier_factor = 4 * np.pi / (omega0 + np.sqrt(2 + omega0**2))
    scales = periods_quarters / fourier_factor
    coefficients = np.empty((len(scales), len(values)), dtype=complex)
    correction = np.exp(-(omega0**2) / 2)

    for row, scale in enumerate(scales):
        radius = int(np.ceil(8 * scale))
        offsets = np.arange(-radius, radius + 1, dtype=float)
        normalized_time = offsets / scale
        wavelet = (
            np.pi ** (-0.25)
            * (np.exp(1j * omega0 * normalized_time) - correction)
            * np.exp(-0.5 * normalized_time**2)
            / np.sqrt(scale)
        )
        coefficients[row] = fftconvolve(values, wavelet, mode="same")
    return coefficients, scales


def wavelet_coherence(
    unemployment: np.ndarray,
    chargeoff: np.ndarray,
    periods_quarters: np.ndarray,
    voices_per_octave: int = 12,
    omega0: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate smoothed Morlet wavelet coherence and phase.

    Both series are linearly detrended and standardized before transforming.
    Coherence and cross-phase are smoothed in time and log-scale. Values outside
    the Morlet cone of influence are set to NaN because edge effects dominate.

    Args:
        unemployment: Quarterly unemployment observations.
        chargeoff: Quarterly charge-off observations.
        periods_quarters: Fourier periods in quarters.
        voices_per_octave: Density of the log-spaced period grid.
        omega0: Central angular frequency of the Morlet wavelet.

    Returns:
        A tuple of coherence, phase in radians, and cone-of-influence boundary
        in quarters (one boundary value per time observation).

    Raises:
        ValueError: The inputs have different lengths, are constant, or do not
            define a valid smoothing grid.
    """
    unemployment = np.asarray(unemployment, dtype=float)
    chargeoff = np.asarray(chargeoff, dtype=float)
    periods_quarters = np.asarray(periods_quarters, dtype=float)
    if unemployment.ndim != 1 or chargeoff.ndim != 1 or len(unemployment) != len(chargeoff):
        raise ValueError("unemployment and chargeoff must be one-dimensional and equally sized")
    if len(unemployment) < 8 or not np.isfinite(unemployment).all() or not np.isfinite(chargeoff).all():
        raise ValueError("wavelet inputs must contain at least eight finite observations")
    if voices_per_octave < 1:
        raise ValueError("voices_per_octave must be positive")
    if (
        periods_quarters.ndim != 1
        or len(periods_quarters) < 2
        or not np.isfinite(periods_quarters).all()
        or (periods_quarters <= 0).any()
        or not np.all(np.diff(periods_quarters) > 0)
    ):
        raise ValueError("at least two increasing positive finite periods are required")

    x = detrend(unemployment, type="linear")
    y = detrend(chargeoff, type="linear")
    x_scale = x.std()
    y_scale = y.std()
    if x_scale == 0 or y_scale == 0:
        raise ValueError("wavelet inputs must not be constant")
    x = x / x_scale
    y = y / y_scale

    wx, scales = morlet_cwt(x, periods_quarters, omega0)
    wy, _ = morlet_cwt(y, periods_quarters, omega0)
    cross = wx * np.conj(wy) / scales[:, None]
    power_x = np.abs(wx) ** 2 / scales[:, None]
    power_y = np.abs(wy) ** 2 / scales[:, None]

    time_sigma = np.maximum(scales / np.sqrt(2), 0.5)
    scale_sigma = max(0.5, 0.6 * voices_per_octave / 2.355)

    def smooth(values: np.ndarray) -> np.ndarray:
        by_time = np.vstack(
            [
                gaussian_filter1d(row, sigma=sigma, mode="nearest")
                for row, sigma in zip(values, time_sigma)
            ]
        )
        if np.iscomplexobj(by_time):
            return (
                gaussian_filter1d(by_time.real, sigma=scale_sigma, axis=0, mode="nearest")
                + 1j * gaussian_filter1d(by_time.imag, sigma=scale_sigma, axis=0, mode="nearest")
            )
        return gaussian_filter1d(by_time, sigma=scale_sigma, axis=0, mode="nearest")

    smooth_cross = smooth(cross)
    smooth_x = smooth(power_x)
    smooth_y = smooth(power_y)
    denominator = smooth_x * smooth_y
    coherence = np.abs(smooth_cross) ** 2 / np.maximum(denominator, np.finfo(float).tiny)
    coherence = np.clip(coherence, 0, 1)
    phase = np.angle(smooth_cross)

    time = np.arange(len(x))
    edge_distance = np.minimum(time, len(x) - 1 - time)
    fourier_factor = 4 * np.pi / (omega0 + np.sqrt(2 + omega0**2))
    coi_quarters = edge_distance * fourier_factor / np.sqrt(2)
    outside_coi = periods_quarters[:, None] > coi_quarters[None, :]
    coherence[outside_coi] = np.nan
    phase[outside_coi] = np.nan
    return coherence, phase, coi_quarters


def episode_summary(
    coherence: np.ndarray,
    phase: np.ndarray,
    periods_years: np.ndarray,
    quarters: pd.PeriodIndex,
    min_period_years: float = 2,
    max_period_years: float = 8,
    high_coherence: float = 0.5,
) -> pd.DataFrame:
    """Summarize descriptive coherence within selected historical episodes.

    Args:
        coherence: Period-by-time coherence values, with edge cells as NaN.
        phase: Period-by-time cross-phase in radians.
        periods_years: Period associated with each coherence row.
        quarters: Time index associated with each coherence column.
        min_period_years: Lower business-cycle period bound.
        max_period_years: Upper business-cycle period bound.
        high_coherence: Descriptive threshold used to summarize strong cells.

    Returns:
        One row per configured episode, including median coherence, the share
        above threshold, circular mean phase among strong cells, and the
        strongest observed time-scale location.
    """
    scale_mask = (periods_years >= min_period_years) & (periods_years <= max_period_years)
    rows = []
    for name, (start, end) in EPISODES.items():
        time_mask = (quarters >= pd.Period(start, freq="Q")) & (
            quarters <= pd.Period(end, freq="Q")
        )
        selected = coherence[np.ix_(scale_mask, time_mask)]
        selected_phase = phase[np.ix_(scale_mask, time_mask)]
        valid = np.isfinite(selected)
        values = selected[valid]
        strong = valid & (selected >= high_coherence)
        strong_count = int(strong.sum())
        if values.size:
            local = np.where(valid, selected, -np.inf)
            row, col = np.unravel_index(np.argmax(local), local.shape)
            selected_periods = periods_years[scale_mask]
            selected_quarters = quarters[time_mask]
            peak_period = float(selected_periods[row])
            peak_quarter = str(selected_quarters[col])
            median = float(np.median(values))
            share_high = float(strong.sum() / valid.sum())
        else:
            peak_period = np.nan
            peak_quarter = None
            median = np.nan
            share_high = np.nan
        in_phase = strong & (np.abs(selected_phase) <= np.pi / 4)
        in_phase_share = float(in_phase.sum() / strong_count) if strong_count else np.nan
        strong_phases = selected_phase[strong]
        mean_phase = (
            float(np.angle(np.mean(np.exp(1j * strong_phases))))
            if strong_count
            else np.nan
        )
        rows.append(
            {
                "episode": name,
                "start": start,
                "end": end,
                "median_coherence_2_8y": median,
                "share_coherence_ge_0_5": share_high,
                "in_phase_share_when_ge_0_5": in_phase_share,
                "mean_phase_when_ge_0_5_radians": mean_phase,
                "peak_period_years": peak_period,
                "peak_quarter": peak_quarter,
            }
        )
    return pd.DataFrame(rows)


def analyze(
    data: pd.DataFrame,
    output: Path,
    min_period_years: float = 1,
    max_period_years: float = 12,
    voices_per_octave: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate coherence, save wavelet results, and create a summary plot.

    Args:
        data: Continuous quarterly data indexed by PeriodIndex.
        output: Directory for CSV results and the PNG plot.
        min_period_years: Shortest CWT period to calculate.
        max_period_years: Longest CWT period to calculate.
        voices_per_octave: Number of log-scale steps per octave.

    Returns:
        A tuple of the tidy time-scale coherence results and episode summary.

    Raises:
        ValueError: Period limits are invalid or the input index is not
            continuous quarterly data.
    """
    if min_period_years <= 0 or max_period_years <= min_period_years:
        raise ValueError("period limits must be positive and max_period_years must exceed min_period_years")
    required = {"chargeoff", "unemployment"}
    if data.empty or not required.issubset(data.columns):
        raise ValueError(f"data must contain non-empty {sorted(required)} columns")
    if voices_per_octave < 1:
        raise ValueError("voices_per_octave must be positive")
    if not isinstance(data.index, pd.PeriodIndex) or not data.index.equals(
        pd.period_range(data.index[0], data.index[-1], freq="Q")
    ):
        raise ValueError("data must have a continuous quarterly PeriodIndex")

    periods_years = min_period_years * 2 ** (
        np.arange(
            int(np.ceil(np.log2(max_period_years / min_period_years) * voices_per_octave)) + 1
        )
        / voices_per_octave
    )
    periods_years = periods_years[periods_years <= max_period_years]
    periods_quarters = periods_years * 4
    coherence, phase, coi_quarters = wavelet_coherence(
        data["unemployment"].to_numpy(),
        data["chargeoff"].to_numpy(),
        periods_quarters,
        voices_per_octave=voices_per_octave,
    )

    output.mkdir(parents=True, exist_ok=True)
    quarters = data.index
    tidy = pd.DataFrame(
        {
            "quarter": np.tile(quarters.astype(str), len(periods_years)),
            "period_years": np.repeat(periods_years, len(quarters)),
            "coherence": coherence.ravel(),
            "phase_radians": phase.ravel(),
        }
    )
    tidy.to_csv(output / "wavelet_coherence.csv", index=False)
    coi = pd.DataFrame({"quarter": quarters.astype(str), "coi_period_years": coi_quarters / 4})
    coi.to_csv(output / "wavelet_coi.csv", index=False)
    summary = episode_summary(coherence, phase, periods_years, quarters)
    summary.to_csv(output / "episode_summary.csv", index=False)
    _plot_wavelet(coherence, phase, periods_years, quarters, coi_quarters, output / "wavelet_coherence.png")
    return tidy, summary


def _plot_wavelet(
    coherence: np.ndarray,
    phase: np.ndarray,
    periods_years: np.ndarray,
    quarters: pd.PeriodIndex,
    coi_quarters: np.ndarray,
    output: Path,
) -> None:
    """Save a coherence heatmap with cone-of-influence and phase arrows."""
    dates = quarters.to_timestamp(how="start")
    date_values = mdates.date2num(dates.to_pydatetime())
    mesh = np.ma.masked_invalid(coherence)
    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    image = ax.pcolormesh(
        date_values,
        periods_years,
        mesh,
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    coi_years = coi_quarters / 4
    ax.plot(dates, coi_years, color="white", linewidth=1.2, label="Cone of influence")
    # Arrows point right for in-phase and left for anti-phase relationships.
    time_step = max(1, len(quarters) // 24)
    scale_step = max(1, len(periods_years) // 10)
    selected = np.ix_(np.arange(0, len(periods_years), scale_step), np.arange(0, len(quarters), time_step))
    arrow_coherence = coherence[selected]
    arrow_phase = phase[selected]
    keep = np.isfinite(arrow_coherence) & (arrow_coherence >= 0.5)
    arrow_dates, arrow_periods = np.meshgrid(
        date_values[::time_step], periods_years[::scale_step]
    )
    ax.quiver(
        arrow_dates[keep],
        arrow_periods[keep],
        np.cos(arrow_phase[keep]),
        np.sin(arrow_phase[keep]),
        color="white",
        pivot="mid",
        angles="uv",
        scale_units="inches",
        scale=10,
        width=0.0025,
    )
    ax.set_yscale("log", base=2)
    ax.set_ylim(float(periods_years[-1]), float(periods_years[0]))
    ax.set_yticks([1, 2, 4, 8, 12])
    ax.set_yticklabels(["1", "2", "4", "8", "12"])
    ax.set_ylabel("Fourier period (years)")
    ax.set_title("Morlet wavelet coherence: unemployment and consumer charge-offs")
    ax.set_xlabel("Quarter")
    fig.colorbar(image, ax=ax, label="Squared wavelet coherence")
    ax.plot([], [], color="white", label="Right arrow: in-phase; left: anti-phase")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run(data_path: Path, output: Path) -> None:
    """Load the quarterly snapshot and generate the wavelet analysis artifacts."""
    data = load_quarterly_data(data_path)
    _, summary = analyze(data, output)
    print(f"Analyzed {data.index[0]}–{data.index[-1]} ({len(data)} quarters)")
    print(f"Wavelet outputs: {output}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def main() -> None:
    """Parse command-line paths and run the wavelet analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/quarterly_data.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/wavelet"))
    args = parser.parse_args()
    run(args.data, args.output)


if __name__ == "__main__":
    main()
