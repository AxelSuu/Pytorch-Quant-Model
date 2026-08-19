# PyQuant

Probabilistic equity forecasting with a [Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363)
with real market data vendor integration.

[![CI](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/ci.yml)
[![Nightly](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/nightly.yml/badge.svg)](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/nightly.yml)

![nvo.png](nvo.png)

## Does it beat a benchmark?

This is the project's central research problem. The TFT is a multi-horizon time series forecasting model, but the data is a near-random-walk series, so the baseline is hard to beat.

## Quickstart

Defaults: 5 years of daily bars, a 60-day lookback, a 5-day horizon, p10/p50/p90 quantiles,
up to 30 epochs with early stopping, and a 60-trading-day validation holdout.
PyQuant uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pyquant train AAPL       # train a TFT  ->  checkpoints/AAPL/
uv run pyquant forecast AAPL    # 5-day p10/p50/p90 forecast + PNG fan chart
uv run pyquant explain AAPL     # which features and which days drove it
```

## API keys (optional)

Copy `.env.example` to `.env`.

| Key | Unlocks | Free key |
|-----|---------|----------|
| `FRED_API_KEY` | Macro features (Fed funds, CPI, yield curve) | https://fredaccount.stlouisfed.org/apikeys |
| `FINNHUB_API_KEY` | News headlines for sentiment scoring | https://finnhub.io/register |

## License

MIT.
