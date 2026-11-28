CRPS skill vs `ewma_fhs` (positive = better), 5-day horizon, 95% moving-block bootstrap interval (block 20 days).

| Model | Skill | 95% CI | Better / worse / symbols | Coverage (nominal 80%) |
|---|---:|---:|---:|---:|
| chronos2_market | +0.2% | [-0.1%, +0.5%] | 3 / 0 / 15 | 78.6% |
| chronos2 | +0.2% | [-0.0%, +0.5%] | 3 / 0 / 15 | 79.4% |
| historical | +0.1% | [-0.2%, +0.5%] | 3 / 0 / 15 | 80.0% |
| ewma_fhs | +0.0% | reference | 0 / 0 / 15 | 79.8% |

| Symbol | chronos2_market | chronos2 | historical |
|---|---:|---:|---:|
| AAPL | -0.2% | -0.2% | -0.6% |
| AMZN | +0.5% | +0.4% ▲ | +0.3% |
| BAC | +0.4% | +0.3% | +0.5% |
| CAT | +0.2% | +0.3% | -0.1% |
| CVX | +0.1% | -0.1% | +0.1% |
| GS | +0.7% ▲ | +0.7% ▲ | +0.7% ▲ |
| JNJ | -0.0% | +0.0% | -0.1% |
| JPM | +0.3% | +0.1% | +0.3% |
| KO | -0.0% | -0.0% | -0.2% |
| MSFT | +0.1% | +0.2% | +0.0% |
| NVDA | -0.2% | +0.0% | -0.5% |
| NVO | +1.1% ▲ | +0.7% ▲ | +0.9% ▲ |
| UNH | +0.9% ▲ | +0.9% | +1.2% ▲ |
| WMT | +0.1% | +0.2% | -0.0% |
| XOM | -0.1% | -0.1% | -0.3% |

▲/▼: interval excludes zero.
