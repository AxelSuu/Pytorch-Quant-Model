"""Matplotlib PNG chart export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pyquant.analysis.forecast import Forecast


def _mpl():
    """Matplotlib's pyplot, imported lazily with the non-interactive Agg backend.

    Keeps CLI startup fast for commands that never chart.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as mpl

    return mpl


def export_fan_chart(forecast: Forecast, path: Path) -> Path:
    """Write a Matplotlib PNG of the price history + forecast fan (p10/p50/p90)."""
    mpl = _mpl()

    path.parent.mkdir(parents=True, exist_ok=True)
    hist = forecast.history
    # Forecast.forecast_dates is the same calendar the prediction rows were built
    # from, so the axis labels cannot drift from the decoded steps.
    fut = list(forecast.forecast_dates)

    fig, ax = mpl.subplots(figsize=(11, 5))
    ax.plot(hist.index, hist.values, color="#1f77b4", label="history")

    lo, hi = forecast.quantiles[0], forecast.quantiles[-1]
    last_date, last_close = forecast.last_date, forecast.current_price

    # The main band is drawn first, keyed exactly to `fut` (== forecast_dates)
    # -- invariant 8's test spies on fill_between and asserts its *first* call
    # matches Forecast.forecast_dates exactly, so nothing may be prepended onto
    # this series or drawn ahead of it.
    ax.fill_between(
        fut,
        forecast.quantile_series(lo),
        forecast.quantile_series(hi),
        color="#ff7f0e",
        alpha=0.25,
        linewidth=0,
        label=f"p{int(lo * 100)}–p{int(hi * 100)}",
    )
    if 0.5 in forecast.quantiles:
        ax.plot(fut, forecast.quantile_series(0.5), "--", color="#ff7f0e", label="median")

    # Bridge the visual gap between the last observed close and the forecast's
    # first decoded step, as a separate draw call after the ones above:
    # plotted alone, the band and the median line both start cold at
    # fut[0] already at their first-step values, which reads as the band
    # popping in offset from history rather than fanning out of it -- an
    # artifact of this rendering function, not of the underlying forecast (the
    # reconstructed price band itself widens monotonically with horizon; see
    # log_return_quantiles_to_price_band). Drawing it after, rather than
    # before or merged into, the calls above keeps their x-values exactly
    # `fut` for invariant 8; the two only touch at the single point x=fut[0],
    # so draw order has no visible effect on the rendered fill/line color.
    ax.fill_between(
        [last_date, fut[0]],
        [last_close, forecast.quantile_series(lo)[0]],
        [last_close, forecast.quantile_series(hi)[0]],
        color="#ff7f0e",
        alpha=0.25,
        linewidth=0,
    )
    if 0.5 in forecast.quantiles:
        ax.plot(
            [last_date, fut[0]],
            [last_close, forecast.median[0]],
            "--",
            color="#ff7f0e",
            alpha=0.6,
        )

    ax.set_title(f"{forecast.symbol} — {forecast.horizon}-day forecast")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    mpl.close(fig)
    return path


def export_importance_chart(top_features: list[tuple[str, float]], path: Path) -> Path:
    """Write a Matplotlib PNG horizontal bar chart of feature importance."""
    mpl = _mpl()

    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f for f, _ in top_features][::-1]
    vals = [w * 100 for _, w in top_features][::-1]

    fig, ax = mpl.subplots(figsize=(8, max(2.5, len(names) * 0.4)))
    ax.barh(names, vals, color="#d62728")
    ax.set_xlabel("Importance (%)")
    ax.set_title("Feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    mpl.close(fig)
    return path


def export_attention_chart(attention: np.ndarray, path: Path) -> Path:
    """Write a Matplotlib PNG bar chart of temporal attention over the lookback window."""
    mpl = _mpl()

    path.parent.mkdir(parents=True, exist_ok=True)
    x = list(range(-len(attention) + 1, 1))  # days relative to "today" (0)

    fig, ax = mpl.subplots(figsize=(8, 3.5))
    ax.bar(x, attention, color="#ff7f0e")
    ax.set_xlabel("days ago -> today")
    ax.set_title("Temporal attention")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    mpl.close(fig)
    return path
