# PyQuant

Probabilistic equity forecasting: a [Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363)
trained on prices, macro, sector and news data, measured against volatility baselines and a
zero-shot time-series foundation model ([Chronos-2](https://arxiv.org/abs/2510.15821)).

[![CI](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/ci.yml)
[![Nightly](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/nightly.yml/badge.svg)](https://github.com/AxelSuu/Pytorch-Quant-Model/actions/workflows/nightly.yml)

![nvo.png](nvo.png)

## Does it beat a benchmark?

No. Nothing forecasts the distribution of daily returns better than a textbook volatility
model, and the TFT is slightly worse. 15 large caps across six sectors, a forecast at each of
the last 250 trading days, 5-day horizon, data through 2026-11-27:

| Model | CRPS skill vs EWMA | 95% CI | Better / worse / symbols | Coverage (nominal 80%) |
|---|---:|---:|---:|---:|
| historical | +0.3% | [-0.1%, +0.8%] | 4 / 0 / 15 | 76.7% |
| chronos2_market | +0.1% | [-0.1%, +0.4%] | 2 / 0 / 15 | 77.2% |
| ewma_fhs | | reference | | 78.0% |
| chronos2 | -0.0% | [-0.2%, +0.2%] | 0 / 1 / 15 | 77.9% |
| tft | -0.5% | [-0.9%, +0.0%] | 0 / 2 / 15 | 74.6% |

The TFT is significantly worse on 2 symbols and better on none. It has the least calibrated band
and needs about 28 minutes of training per symbol, against about 30 seconds of inference for
zero-shot Chronos-2. Over four years (1000 origins, the cheap models only) every challenger lands
within 0.2% of EWMA, every interval spans zero, and every 80% band covers 79-80%.

Point forecasts carry nothing for any model: the median is no better than predicting a zero
return, and directional accuracy is 51.5-52.3%. What is forecastable is volatility, and an EWMA
already captures it. Per-symbol tables: [one year](results/benchmark.md),
[four years](results/benchmark_1000.md).

```bash
uv run pyquant benchmark AAPL MSFT NVDA JPM GS BAC XOM CVX JNJ UNH NVO AMZN WMT KO CAT \
  --no-sentiment
uv run pyquant benchmark AAPL MSFT NVDA JPM GS BAC XOM CVX JNJ UNH NVO AMZN WMT KO CAT \
  --no-sentiment --origins 1000 --out results/benchmark_1000 \
  --models historical,ewma_fhs,chronos2,chronos2_market
```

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

`pyquant --help` lists the rest: walk-forward `backtest`, multi-symbol `sweep`, Optuna `tune`,
`scan`, options `snapshot`, `doctor` and `cache`.

## The benchmark

`pyquant benchmark` issues a forecast at each of the last 250 trading days per symbol: deciles of
each of the next 5 daily log returns, using only data up to that day. Log returns are scale-free,
so scores pool across symbols.

| Model | What it is |
|---|---|
| `historical` | Empirical quantiles of the trailing 252 daily returns |
| `ewma_fhs` | Filtered historical simulation: RiskMetrics EWMA volatility (λ = 0.94) times empirical standardized shocks. The reference. |
| `chronos2` | Chronos-2 zero-shot on 512 days of returns |
| `chronos2_market` | Same, with SPY returns and VIX as past covariates |
| `tft` | The project's TFT on the full feature panel, log-return target, refit every 50 origins on purged, embargoed history |

The score is CRPS (mean pinball loss over the deciles), paired per origin against `ewma_fhs`.
Intervals are 95% moving-block bootstraps (20-day blocks) over origins. Pooled across symbols,
differentials are averaged per date first, so a market-wide shock counts once. Forecasts persist
under `results/benchmark/`, so a run resumes, symbols can be split across processes, and
`--report-only` re-scores without recomputing.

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
