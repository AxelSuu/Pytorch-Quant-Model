from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyquant.experiments import benchmark as bench
from pyquant.forecasters.base import log_returns, realized
from pyquant.forecasters.baselines import (
    EWMAFilteredHistorical,
    HistoricalQuantiles,
    ewma_variance,
)

Q = bench.DEFAULT_QUANTILES


def _panel(n: int = 900, seed: int = 0, regime_vol: bool = True) -> pd.DataFrame:
    """Close prices whose volatility switches regime every 100 days."""
    rng = np.random.default_rng(seed)
    vol = np.where((np.arange(n) // 100) % 2 == 0, 0.005, 0.03) if regime_vol else 0.015
    r = rng.standard_normal(n) * vol
    df = pd.DataFrame(
        {"Close": 100 * np.exp(np.cumsum(r))}, index=pd.bdate_range("2020-01-01", periods=n)
    )
    df.index.name = "Date"
    return df


def test_realized_is_the_horizon_after_each_origin():
    panel = _panel(50)
    r = log_returns(panel)
    got = realized(panel, np.array([10, 20]), 3)
    np.testing.assert_allclose(got, [r[11:14], r[21:24]])


def test_ewma_variance_follows_the_riskmetrics_recursion():
    r = np.r_[np.nan, np.arange(1, 31) / 100]
    var = ewma_variance(r, lam=0.9, warmup=5)
    assert np.isnan(var[:5]).all()
    assert var[5] == pytest.approx(np.var(r[1:6]))
    assert var[6] == pytest.approx(0.9 * var[5] + 0.1 * r[6] ** 2)


@pytest.mark.parametrize("forecaster", [HistoricalQuantiles(), EWMAFilteredHistorical()])
def test_baselines_never_read_past_the_origin(forecaster):
    panel = _panel()
    origins = np.array([600, 700, 800])
    before = forecaster.forecast(panel, origins, 5, Q)
    tampered = panel.copy()
    tampered.iloc[601:, 0] *= np.exp(np.random.default_rng(1).standard_normal(299))
    after = forecaster.forecast(tampered, origins[:1], 5, Q)
    np.testing.assert_allclose(before[:1], after)
    assert before.shape == (3, 5, len(Q))
    assert (np.diff(before, axis=-1) >= 0).all()


def test_ewma_beats_historical_when_volatility_clusters():
    panel = _panel()
    origins = bench.last_origins(len(panel), 300, 5)
    actuals = realized(panel, origins, 5)
    hist = bench.pinball_per_origin(
        actuals, HistoricalQuantiles().forecast(panel, origins, 5, Q), Q
    )
    ewma = bench.pinball_per_origin(
        actuals, EWMAFilteredHistorical().forecast(panel, origins, 5, Q), Q
    )
    assert ewma.mean() < 0.97 * hist.mean()


class _FakePipeline:
    def __init__(self):
        self.inputs = None

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        import torch

        self.inputs = inputs
        out = [torch.zeros(1, prediction_length, len(quantile_levels)) for _ in inputs]
        return out, out


def test_chronos_sees_each_origins_trailing_context_and_nothing_after(monkeypatch, caplog):
    from pyquant.forecasters import chronos

    fake = _FakePipeline()
    monkeypatch.setattr(chronos, "_pipeline", lambda model_id: fake)
    panel = _panel(300)
    panel["SEC_SPY"] = np.arange(300.0)
    r = log_returns(panel)

    f = chronos.ChronosForecaster(context=50, covariates=["SEC_SPY", "VIX"])
    preds = f.forecast(panel, np.array([10, 200]), 5, Q)

    assert preds.shape == (2, 5, len(Q))
    early, late = fake.inputs
    np.testing.assert_allclose(early["target"], r[1:11])
    np.testing.assert_allclose(late["target"], r[151:201])
    np.testing.assert_allclose(late["past_covariates"]["SEC_SPY"], np.arange(151.0, 201.0))
    assert "VIX" not in late["past_covariates"]
    assert "VIX" in caplog.text


@pytest.fixture
def tft_bench_settings(settings):
    settings.training.max_encoder_length = 15
    settings.training.batch_size = 32
    settings.training.max_epochs = 25
    settings.training.early_stopping_patience = 8
    settings.training.selection_days = 30
    settings.tft.hidden_size = 8
    settings.tft.hidden_continuous_size = 4
    return settings


@pytest.mark.slow
def test_tft_forecaster_aligns_forecasts_with_their_origins(tft_bench_settings):
    """A feature that sets tomorrow's return is only useful if origin o's forecast
    really is for o + 1 -- an off-by-one anywhere in the time_idx mapping kills it."""
    from pyquant.forecasters.tft import TFTForecaster
    from tests.test_learnability import _signal_panel

    panel = _signal_panel(n=400)
    origins = bench.last_origins(len(panel), 40, 1)
    preds = TFTForecaster(tft_bench_settings, refit_every=40).forecast(panel, origins, 1, Q)
    median = preds[:, 0, Q.index(0.5)]
    actual = realized(panel, origins, 1)[:, 0]
    assert np.corrcoef(median, actual)[0, 1] > 0.8


@pytest.mark.slow
def test_tft_forecaster_never_reads_past_the_last_origin(tft_bench_settings):
    from pyquant.forecasters.tft import TFTForecaster

    tft_bench_settings.training.max_epochs = 2
    panel = _panel(400)
    origins = np.arange(330, 340)
    f = TFTForecaster(tft_bench_settings, refit_every=10)
    before = f.forecast(panel, origins, 3, Q)
    tampered = panel.copy()
    tampered.iloc[340:, 0] *= 1.5
    np.testing.assert_allclose(before, f.forecast(tampered, origins, 3, Q), rtol=1e-5)
