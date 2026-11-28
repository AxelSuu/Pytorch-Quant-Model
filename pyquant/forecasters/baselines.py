"""Probabilistic baselines in daily log-return space.

Point baselines ("predict no change") are the wrong opponent for a quantile
forecaster: the median of a daily return is ~0 for every model, so point skill
is near zero by construction. What *is* forecastable in daily equity returns is
their scale -- volatility clusters -- so the honest bar is a volatility model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pyquant.forecasters.base import log_returns


@dataclass
class HistoricalQuantiles:
    """Empirical quantiles of the trailing ``window`` daily returns, flat across the horizon.

    The climatological forecast: knows the stock's typical return distribution,
    nothing about the current regime.
    """

    window: int = 252
    name: str = "historical"

    def forecast(
        self, panel: pd.DataFrame, origins: np.ndarray, horizon: int, quantiles: list[float]
    ) -> np.ndarray:
        """See :meth:`pyquant.forecasters.base.Forecaster.forecast`."""
        r = log_returns(panel)
        out = np.empty((len(origins), horizon, len(quantiles)))
        for i, o in enumerate(origins):
            hist = r[max(1, o - self.window + 1) : o + 1]
            out[i] = np.quantile(hist, quantiles)[None, :]
        return out


def ewma_variance(r: np.ndarray, lam: float, warmup: int = 20) -> np.ndarray:
    """RiskMetrics variance; entry ``t`` uses returns through ``t`` (a forecast for ``t + 1``).

    ``r[0]`` is NaN (no prior close) and is skipped. Seeded with the sample
    variance of the first ``warmup`` returns.
    """
    var = np.full(len(r), np.nan)
    if len(r) <= warmup:
        return var
    var[warmup] = np.var(r[1 : warmup + 1])
    for t in range(warmup + 1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r[t] ** 2
    return var


@dataclass
class EWMAFilteredHistorical:
    """Filtered historical simulation: EWMA volatility times empirical standardized shocks.

    The standard risk-desk benchmark. ``sigma_o`` scales every horizon step
    (EWMA's term structure is flat); the shock quantiles come from the trailing
    ``window`` returns, each divided by the volatility forecast made the day
    before it, so fat tails and skew survive the rescaling.
    """

    lam: float = 0.94
    window: int = 500
    name: str = "ewma_fhs"

    def forecast(
        self, panel: pd.DataFrame, origins: np.ndarray, horizon: int, quantiles: list[float]
    ) -> np.ndarray:
        """See :meth:`pyquant.forecasters.base.Forecaster.forecast`."""
        r = log_returns(panel)
        sigma = np.sqrt(ewma_variance(r, self.lam))
        z = np.full(len(r), np.nan)
        z[1:] = r[1:] / sigma[:-1]
        out = np.empty((len(origins), horizon, len(quantiles)))
        for i, o in enumerate(origins):
            shocks = z[max(1, o - self.window + 1) : o + 1]
            shocks = shocks[np.isfinite(shocks)]
            if not np.isfinite(sigma[o]) or len(shocks) < 20:
                raise ValueError(f"origin {o} has too little history for {self.name}")
            out[i] = (sigma[o] * np.quantile(shocks, quantiles))[None, :]
        return out
