"""The project's Temporal Fusion Transformer as a benchmark forecaster."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pyquant.config import Settings

_GROUP = "BENCH"


@dataclass
class TFTForecaster:
    """Trains on the full feature panel with a log-return target, refitting every ``refit_every`` origins.

    Origins are processed in date order in blocks; each block gets a fresh model
    trained only on data purged before the block's first origin, so a block's
    later origins are forecast by a model up to ``refit_every`` days stale --
    the realistic "retrain monthly" deployment, and far cheaper than one fit
    per origin.
    """

    settings: Settings
    refit_every: int = 50
    max_epochs: int | None = None
    name: str = "tft"

    def forecast(
        self, panel: pd.DataFrame, origins: np.ndarray, horizon: int, quantiles: list[float]
    ) -> np.ndarray:
        """See :meth:`pyquant.forecasters.base.Forecaster.forecast`."""
        from pyquant.data.dataset import align_time_index, panel_to_long
        from pyquant.models import tft

        settings = self.settings.model_copy(deep=True)
        settings.training.target = "log_return"
        settings.training.max_prediction_length = horizon
        settings.tft.quantiles = list(quantiles)

        df = align_time_index(panel_to_long(panel, _GROUP))
        idx_by_date = dict(zip(df["Date"], df["time_idx"], strict=True))
        time_idx = np.array([idx_by_date[panel.index[o]] for o in origins])

        out = np.empty((len(origins), horizon, len(quantiles)))
        order = np.argsort(time_idx, kind="stable")
        for start in range(0, len(order), self.refit_every):
            block = order[start : start + self.refit_every]
            out[block] = tft.fit_predict_origins(
                df, settings, time_idx[block].tolist(), max_epochs=self.max_epochs
            )
        return out
