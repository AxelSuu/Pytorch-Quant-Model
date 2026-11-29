# PyQuant

Probabilistic equity forecasting: a [Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363)
trained on prices, macro, sector and news data, measured against volatility baselines and a
zero-shot time-series foundation model ([Chronos-2](https://arxiv.org/abs/2510.15821)).

[![CI](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/ci.yml)
[![Nightly](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/nightly.yml/badge.svg)](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/nightly.yml)

![nvo.png](nvo.png)

## Quickstart

PyQuant uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra foundation                 # foundation = Chronos-2; drop it for TFT only
uv run pyquant forecast AAPL --zero-shot   # Chronos-2 forecast, no training, any ticker
uv run pyquant train AAPL                  # train a TFT  ->  checkpoints/AAPL/
uv run pyquant forecast AAPL               # 5-day p10/p50/p90 forecast + PNG fan chart
uv run pyquant explain AAPL                # which features and which days drove it
uv run pyquant benchmark AAPL MSFT JPM     # score every model on the last 250 days
```


## API keys (optional)

Copy `.env.example` to `.env`.

| Key | Unlocks | Free key |
|-----|---------|----------|
| `FRED_API_KEY` | Macro features (Fed funds, CPI, yield curve) | https://fredaccount.stlouisfed.org/apikeys |
| `FINNHUB_API_KEY` | News headlines for sentiment scoring | https://finnhub.io/register |

## Development

```bash
uv sync --extra dev
uv run pytest -q -m "not slow"   # the CI gate; network-free
uv run pytest -q -m slow         # trains real models; runs nightly
```

## License

MIT.
