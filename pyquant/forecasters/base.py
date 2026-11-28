"""The contract every benchmarked forecaster implements.

All forecasters are scored on the same object: quantiles of the *daily log
return* ``r[o + h] = log(Close[o + h] / Close[o + h - 1])`` for ``h = 1..H``,
issued at origin ``o`` using only panel rows ``<= o``. Log returns are scale-free,
so scores pool across symbols, and they are the native target of every model
here (the TFT with ``target=log_return``, Chronos fed returns, the baselines).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class Forecaster(Protocol):
    """Issues quantile forecasts of daily log returns at many origins at once."""

    name: str

    def forecast(
        self,
        panel: pd.DataFrame,
        origins: np.ndarray,
        horizon: int,
        quantiles: list[float],
    ) -> np.ndarray:
        """Quantile forecasts, shape ``(len(origins), horizon, len(quantiles))``.

        ``panel`` is date-indexed with at least a ``Close`` column; ``origins``
        are integer row positions into it. Row ``i`` of the result may depend on
        ``panel.iloc[: origins[i] + 1]`` only.
        """
        ...


def log_returns(panel: pd.DataFrame) -> np.ndarray:
    """Daily log returns aligned to ``panel`` rows; the first entry is NaN."""
    close = panel["Close"].to_numpy(dtype=float)
    out = np.full(len(close), np.nan)
    out[1:] = np.log(close[1:] / close[:-1])
    return out


def realized(panel: pd.DataFrame, origins: np.ndarray, horizon: int) -> np.ndarray:
    """The returns each origin's forecast is scored against, ``(len(origins), horizon)``."""
    r = log_returns(panel)
    origins = np.asarray(origins, dtype=int)
    if origins.max() + horizon >= len(r):
        raise ValueError("an origin's horizon runs past the end of the panel")
    return np.stack([r[o + 1 : o + 1 + horizon] for o in origins])
