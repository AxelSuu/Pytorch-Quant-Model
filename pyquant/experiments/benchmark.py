"""Rolling-origin benchmark: does any model forecast daily returns better than a volatility model?

Every forecaster (see :mod:`pyquant.forecasters`) issues quantile forecasts of
the next ``horizon`` daily log returns at each of the last ``n_origins`` trading
days of each symbol. Forecasts are written to ``out_dir/<SYMBOL>/<model>.npz``
as they are produced, so a run resumes where it stopped, symbols can be split
across processes, and scoring never needs the models again.

Scoring is per origin, so the comparison is paired: each model's CRPS is set
against the reference model's on the same days, and the skill interval comes
from a moving-block bootstrap over origins (blocks absorb both the horizon
overlap and volatility clustering). Pooled across symbols, the per-symbol
differentials are first averaged *per date*, so a market-wide shock that hits
every symbol at once counts once, not N times.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pyquant.analysis.metrics import moving_block_bootstrap_interval
from pyquant.config import Settings
from pyquant.forecasters.base import Forecaster, realized

logger = logging.getLogger(__name__)

DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
REFERENCE = "ewma_fhs"


def _registry() -> dict[str, Callable[[Settings], Forecaster]]:
    from pyquant.forecasters.baselines import EWMAFilteredHistorical, HistoricalQuantiles
    from pyquant.forecasters.chronos import ChronosForecaster
    from pyquant.forecasters.tft import TFTForecaster

    return {
        "historical": lambda s: HistoricalQuantiles(),
        "ewma_fhs": lambda s: EWMAFilteredHistorical(),
        "chronos2": lambda s: ChronosForecaster(),
        "chronos2_market": lambda s: ChronosForecaster(
            covariates=["SEC_SPY", "VIX"], name="chronos2_market"
        ),
        "tft": lambda s: TFTForecaster(s),
    }


def available_models() -> list[str]:
    """Names accepted by :func:`run_benchmark`'s ``models``."""
    return list(_registry())


def last_origins(n_rows: int, n_origins: int, horizon: int) -> np.ndarray:
    """The final ``n_origins`` row positions whose full horizon has been realized."""
    last = n_rows - 1 - horizon
    if n_origins > last:
        raise ValueError(f"{n_origins} origins need more than {n_rows} rows of history")
    return np.arange(last - n_origins + 1, last + 1)


def _save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _matches(path: Path, dates: np.ndarray, quantiles: list[float]) -> bool:
    if not path.exists():
        return False
    with np.load(path) as f:
        return np.array_equal(f["dates"], dates) and np.allclose(f["quantiles"], quantiles)


def run_benchmark(
    symbols: list[str],
    models: list[str],
    settings: Settings,
    out_dir: Path,
    *,
    n_origins: int = 250,
    horizon: int = 5,
    quantiles: list[float] | None = None,
    force: bool = False,
    forecasters: dict[str, Forecaster] | None = None,
) -> None:
    """Produce and persist every (symbol, model) forecast set that is not already on disk.

    ``forecasters`` overrides or extends the registry by name (tests use this
    to inject cheap fakes).
    """
    from pyquant.data.dataset import build_panel

    quantiles = list(quantiles or DEFAULT_QUANTILES)
    registry = _registry()
    resolved: dict[str, Forecaster] = {}
    for name in models:
        if forecasters and name in forecasters:
            resolved[name] = forecasters[name]
        elif name in registry:
            resolved[name] = registry[name](settings)
        else:
            raise ValueError(f"unknown model {name!r}; choose from {sorted(registry)}")

    for symbol in (s.upper() for s in symbols):
        panel = build_panel(symbol, settings)
        origins = last_origins(len(panel), n_origins, horizon)
        dates = panel.index[origins].to_numpy(dtype="datetime64[D]")
        sym_dir = out_dir / symbol
        _save(
            sym_dir / "actuals.npz",
            dates=dates,
            actuals=realized(panel, origins, horizon),
            quantiles=np.array(quantiles),
        )
        for name, forecaster in resolved.items():
            path = sym_dir / f"{name}.npz"
            if not force and _matches(path, dates, quantiles):
                logger.info("%s/%s: cached", symbol, name)
                continue
            t0 = time.perf_counter()
            preds = np.sort(forecaster.forecast(panel, origins, horizon, quantiles), axis=-1)
            elapsed = time.perf_counter() - t0
            _save(path, dates=dates, preds=preds, quantiles=np.array(quantiles), seconds=elapsed)
            logger.info("%s/%s: %d origins in %.1fs", symbol, name, len(origins), elapsed)


@dataclass
class ModelScore:
    """One model on one symbol, over that symbol's origins."""

    symbol: str
    model: str
    n_origins: int
    crps: float
    crps_skill: float
    crps_skill_ci: tuple[float, float]
    coverage: float
    nominal_coverage: float
    point_skill: float
    directional_accuracy: float
    seconds: float

    @property
    def verdict(self) -> str:
        """``better``/``worse`` than the reference when the interval excludes zero."""
        lo, hi = self.crps_skill_ci
        return "better" if lo > 0 else "worse" if hi < 0 else "tie"


@dataclass
class PooledScore:
    """One model across every symbol, with a date-clustered interval."""

    model: str
    n_symbols: int
    crps_skill: float
    crps_skill_ci: tuple[float, float]
    coverage: float
    point_skill: float
    n_better: int
    n_worse: int


@dataclass
class BenchmarkReport:
    """Everything :func:`score_benchmark` computed."""

    reference: str
    horizon: int
    quantiles: list[float]
    block_size: int
    per_symbol: list[ModelScore]
    pooled: list[PooledScore]
    first_origin: str = ""
    last_origin: str = ""

    def to_dict(self) -> dict:
        """JSON-ready form."""
        return {
            "reference": self.reference,
            "horizon": self.horizon,
            "quantiles": self.quantiles,
            "block_size": self.block_size,
            "first_origin": self.first_origin,
            "last_origin": self.last_origin,
            "pooled": [asdict(p) for p in self.pooled],
            "per_symbol": [{**asdict(s), "verdict": s.verdict} for s in self.per_symbol],
        }


def pinball_per_origin(
    actuals: np.ndarray, preds: np.ndarray, quantiles: list[float]
) -> np.ndarray:
    """Mean pinball loss per origin, ``(n_origins,)`` -- the discrete CRPS estimator."""
    q = np.asarray(quantiles)[None, None, :]
    err = actuals[:, :, None] - preds
    return np.maximum(q * err, (q - 1) * err).mean(axis=(1, 2))


def _ratio_skill_interval(
    model_loss: np.ndarray,
    ref_loss: np.ndarray,
    block_size: int,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% moving-block bootstrap interval of ``1 - sum(model) / sum(ref)``."""
    n = len(model_loss)
    block_size = min(block_size, n)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)
    starts = rng.integers(0, n - block_size + 1, size=(n_resamples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_size)[None, None, :]).reshape(n_resamples, -1)[
        :, :n
    ]
    skills = 1.0 - model_loss[idx].sum(axis=1) / ref_loss[idx].sum(axis=1)
    lo, hi = np.quantile(skills, [0.025, 0.975])
    return float(lo), float(hi)


def load_forecasts(out_dir: Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """``{symbol: {"actuals": {...}, model: {...}}}`` from a benchmark directory."""
    results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for sym_dir in sorted(p for p in Path(out_dir).iterdir() if p.is_dir()):
        entry = {}
        for path in sorted(sym_dir.glob("*.npz")):
            if path.name.endswith(".tmp.npz"):
                continue
            with np.load(path) as f:
                entry[path.stem] = {k: f[k] for k in f.files}
        if "actuals" in entry:
            results[sym_dir.name] = entry
    return results


def score_benchmark(
    forecasts: dict[str, dict[str, dict[str, np.ndarray]]],
    *,
    reference: str = REFERENCE,
    block_size: int = 20,
) -> BenchmarkReport:
    """Score every model on every symbol against ``reference``, then pool."""
    per_symbol: list[ModelScore] = []
    # model -> {date: [normalized differentials across symbols]}
    pooled_diffs: dict[str, list[pd.Series]] = {}
    horizon, quantiles = None, None
    all_dates: list[np.datetime64] = []
    for symbol, entry in forecasts.items():
        truth = entry["actuals"]
        actuals, dates = truth["actuals"], truth["dates"]
        all_dates += [dates.min(), dates.max()]
        quantiles = truth["quantiles"].tolist()
        horizon = actuals.shape[1]
        if reference not in entry:
            logger.warning("%s: no %s forecasts, skipped", symbol, reference)
            continue
        losses = {}
        for model, f in entry.items():
            if model == "actuals":
                continue
            if not np.array_equal(f["dates"], dates):
                logger.warning("%s/%s: stale origins, re-run to refresh; skipped", symbol, model)
                continue
            losses[model] = pinball_per_origin(actuals, f["preds"], quantiles)
        ref_loss = losses.get(reference)
        if ref_loss is None:
            continue
        abs_actual = np.abs(actuals).mean()
        for model, loss in losses.items():
            preds = entry[model]["preds"]
            median = preds[:, :, quantiles.index(0.5)]
            nonzero = actuals != 0
            per_symbol.append(
                ModelScore(
                    symbol=symbol,
                    model=model,
                    n_origins=len(loss),
                    crps=float(loss.mean()),
                    crps_skill=float(1 - loss.sum() / ref_loss.sum()),
                    crps_skill_ci=_ratio_skill_interval(loss, ref_loss, block_size),
                    coverage=float(
                        np.mean((actuals >= preds[:, :, 0]) & (actuals <= preds[:, :, -1]))
                    ),
                    nominal_coverage=quantiles[-1] - quantiles[0],
                    point_skill=float(1 - np.abs(actuals - median).mean() / abs_actual),
                    directional_accuracy=float(
                        np.mean(np.sign(median[nonzero]) == np.sign(actuals[nonzero]))
                    ),
                    seconds=float(entry[model].get("seconds", np.nan)),
                )
            )
            pooled_diffs.setdefault(model, []).append(
                pd.Series((ref_loss - loss) / ref_loss.mean(), index=pd.DatetimeIndex(dates))
            )

    pooled = []
    for model, series in pooled_diffs.items():
        by_date = pd.concat(series, axis=1).mean(axis=1).sort_index().to_numpy()
        rows = [s for s in per_symbol if s.model == model]
        ci = (
            moving_block_bootstrap_interval(by_date, block_size, n_resamples=2000, seed=0)
            if model != reference
            else (0.0, 0.0)
        )
        pooled.append(
            PooledScore(
                model=model,
                n_symbols=len(rows),
                crps_skill=float(by_date.mean()),
                crps_skill_ci=ci,
                coverage=float(np.mean([s.coverage for s in rows])),
                point_skill=float(np.mean([s.point_skill for s in rows])),
                n_better=sum(s.verdict == "better" for s in rows),
                n_worse=sum(s.verdict == "worse" for s in rows),
            )
        )
    pooled.sort(key=lambda p: -p.crps_skill)
    return BenchmarkReport(
        reference=reference,
        horizon=int(horizon or 0),
        quantiles=list(quantiles or []),
        block_size=block_size,
        per_symbol=per_symbol,
        pooled=pooled,
        first_origin=str(min(all_dates)) if all_dates else "",
        last_origin=str(max(all_dates)) if all_dates else "",
    )


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def render_markdown(report: BenchmarkReport) -> str:
    """Pooled and per-symbol tables as GitHub-flavoured markdown."""
    lines = [
        f"CRPS skill vs `{report.reference}` (positive = better), {report.horizon}-day horizon, "
        f"95% moving-block bootstrap interval (block {report.block_size} days).",
        "",
        "| Model | Skill | 95% CI | Better / worse / symbols | Coverage (nominal "
        f"{(report.quantiles[-1] - report.quantiles[0]):.0%}) |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in report.pooled:
        ci = (
            "reference"
            if p.model == report.reference
            else f"[{_pct(p.crps_skill_ci[0])}, {_pct(p.crps_skill_ci[1])}]"
        )
        lines.append(
            f"| {p.model} | {_pct(p.crps_skill)} | {ci} | "
            f"{p.n_better} / {p.n_worse} / {p.n_symbols} | {p.coverage:.1%} |"
        )
    models = [p.model for p in report.pooled if p.model != report.reference]
    symbols = list(dict.fromkeys(s.symbol for s in report.per_symbol))
    cells = {(s.symbol, s.model): s for s in report.per_symbol}
    mark = {"better": " ▲", "worse": " ▼", "tie": ""}
    lines += ["", "| Symbol | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models)]
    for sym in symbols:
        row = [
            f"{_pct(c.crps_skill)}{mark[c.verdict]}" if (c := cells.get((sym, m))) else "n/a"
            for m in models
        ]
        lines.append(f"| {sym} | " + " | ".join(row) + " |")
    lines += ["", "▲/▼: interval excludes zero."]
    return "\n".join(lines) + "\n"
