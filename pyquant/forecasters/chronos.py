"""Zero-shot forecasts from Amazon's Chronos-2 time-series foundation model.

Chronos-2 is pretrained on a large corpus of real and synthetic series and
forecasts quantiles without any fitting on our data, so it is a cheap,
leakage-free challenger: if a model trained per symbol cannot beat a model that
has never seen that symbol, the training is not adding much.

Needs the ``foundation`` extra (``uv sync --extra foundation``). Weights
(~120M parameters) download from Hugging Face on first use and run fine on CPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from pyquant.forecasters.base import log_returns

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "amazon/chronos-2"


@lru_cache(maxsize=2)
def _pipeline(model_id: str):
    try:
        from chronos import BaseChronosPipeline
    except ImportError as exc:
        raise ImportError(
            "Chronos forecasts need the 'foundation' extra: uv sync --extra foundation"
        ) from exc
    import torch

    if not logger.isEnabledFor(logging.INFO):
        from huggingface_hub.utils import disable_progress_bars
        from transformers.utils import logging as hf_logging

        disable_progress_bars()
        hf_logging.disable_progress_bar()
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        logging.getLogger("transformers").setLevel(logging.ERROR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading %s on %s", model_id, device)
    return BaseChronosPipeline.from_pretrained(model_id, device_map=device)


@dataclass
class ChronosForecaster:
    """Chronos-2 fed each origin's trailing ``context`` daily log returns.

    ``covariates`` names panel columns passed as *past* covariates (observed up
    to the origin, unknown after it), e.g. ``["SEC_SPY", "VIX"]`` to let the
    model condition on the market. Columns missing from the panel are skipped
    with a warning rather than failing the run.
    """

    context: int = 512
    covariates: list[str] = field(default_factory=list)
    model_id: str = DEFAULT_MODEL
    name: str = "chronos2"

    def forecast(
        self, panel: pd.DataFrame, origins: np.ndarray, horizon: int, quantiles: list[float]
    ) -> np.ndarray:
        """See :meth:`pyquant.forecasters.base.Forecaster.forecast`."""
        r = log_returns(panel)
        covs = [c for c in self.covariates if c in panel.columns]
        missing = sorted(set(self.covariates) - set(covs))
        if missing:
            logger.warning("%s: covariate(s) not in panel, skipped: %s", self.name, missing)
        cov_values = {c: panel[c].to_numpy(dtype=float) for c in covs}

        inputs = []
        for o in origins:
            lo = max(1, o - self.context + 1)
            item: dict = {"target": r[lo : o + 1]}
            if cov_values:
                item["past_covariates"] = {c: v[lo : o + 1] for c, v in cov_values.items()}
            inputs.append(item)

        preds, _ = _pipeline(self.model_id).predict_quantiles(
            inputs, prediction_length=horizon, quantile_levels=list(quantiles)
        )
        # One (n_variates=1, horizon, n_quantiles) tensor per origin.
        return np.stack([p[0].float().cpu().numpy() for p in preds])
