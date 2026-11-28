from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from pyquant.experiments import benchmark as bench
from tests.test_forecasters import _panel

Q = bench.DEFAULT_QUANTILES


def test_last_origins_leave_room_for_a_full_horizon():
    origins = bench.last_origins(100, 10, 5)
    assert origins[-1] + 5 == 99
    assert len(origins) == 10
    with pytest.raises(ValueError):
        bench.last_origins(10, 10, 5)


def test_pinball_per_origin_matches_the_textbook_formula():
    actuals = np.array([[1.0]])
    preds = np.array([[[0.0, 2.0]]])
    # q=0.25 under-forecast by 1 -> 0.25; q=0.75 over-forecast by 1 -> 0.25
    assert bench.pinball_per_origin(actuals, preds, [0.25, 0.75])[0] == pytest.approx(0.25)


def _write(out, symbol, dates, actuals, **models):
    d = out / symbol
    d.mkdir(parents=True)
    np.savez(d / "actuals.npz", dates=dates, actuals=actuals, quantiles=np.array(Q))
    for name, preds in models.items():
        np.savez(d / f"{name}.npz", dates=dates, preds=preds, quantiles=np.array(Q), seconds=1.0)


def _gaussian(sigma: np.ndarray, horizon: int) -> np.ndarray:
    from scipy.stats import norm

    z = norm.ppf(Q)
    return np.repeat((sigma[:, None] * z[None, :])[:, None, :], horizon, axis=1)


def test_scoring_ranks_an_informed_forecaster_above_an_uninformed_one(tmp_path):
    rng = np.random.default_rng(0)
    n, h = 400, 5
    sigma = np.where(np.arange(n) % 80 < 40, 0.005, 0.03)
    actuals = rng.standard_normal((n, h)) * sigma[:, None]
    dates = pd.bdate_range("2024-01-01", periods=n).to_numpy(dtype="datetime64[D]")
    flat = np.full(n, np.sqrt(np.mean(sigma**2)))
    for sym in ("AAA", "BBB"):
        _write(
            tmp_path,
            sym,
            dates,
            actuals,
            ewma_fhs=_gaussian(flat, h),
            oracle=_gaussian(sigma, h),
            same=_gaussian(flat, h),
        )

    report = bench.score_benchmark(bench.load_forecasts(tmp_path))
    pooled = {p.model: p for p in report.pooled}
    assert pooled["oracle"].crps_skill > 0.1
    assert (report.first_origin, report.last_origin) == (str(dates[0]), str(dates[-1]))
    assert pooled["oracle"].crps_skill_ci[0] > 0
    assert pooled["oracle"].n_better == 2
    assert pooled["same"].crps_skill == pytest.approx(0.0)
    assert pooled["same"].n_better == pooled["same"].n_worse == 0
    oracle_cov = next(s for s in report.per_symbol if s.model == "oracle").coverage
    assert oracle_cov == pytest.approx(0.8, abs=0.05)
    assert "oracle" in bench.render_markdown(report)
    json.dumps(report.to_dict())


def test_scoring_skips_forecasts_made_for_other_origins(tmp_path):
    n, h = 60, 2
    dates = pd.bdate_range("2024-01-01", periods=n).to_numpy(dtype="datetime64[D]")
    preds = np.zeros((n, h, len(Q)))
    _write(tmp_path, "AAA", dates, np.zeros((n, h)), ewma_fhs=preds)
    np.savez(tmp_path / "AAA" / "stale.npz", dates=dates + 1, preds=preds, quantiles=np.array(Q))
    report = bench.score_benchmark(bench.load_forecasts(tmp_path))
    assert {s.model for s in report.per_symbol} == {"ewma_fhs"}


class _Counting:
    name = "counting"

    def __init__(self):
        self.calls = 0

    def forecast(self, panel, origins, horizon, quantiles):
        self.calls += 1
        return np.zeros((len(origins), horizon, len(quantiles)))


def test_run_benchmark_persists_and_resumes(monkeypatch, settings, tmp_path):
    panel = _panel(700)
    monkeypatch.setattr("pyquant.data.dataset.build_panel", lambda *a, **k: panel)
    fake = _Counting()
    kwargs = dict(n_origins=100, horizon=5, forecasters={"counting": fake})

    bench.run_benchmark(["aaa"], ["ewma_fhs", "counting"], settings, tmp_path, **kwargs)
    bench.run_benchmark(["aaa"], ["ewma_fhs", "counting"], settings, tmp_path, **kwargs)
    assert fake.calls == 1
    bench.run_benchmark(["aaa"], ["counting"], settings, tmp_path, force=True, **kwargs)
    assert fake.calls == 2

    loaded = bench.load_forecasts(tmp_path)["AAA"]
    assert loaded["counting"]["preds"].shape == (100, 5, len(Q))
    assert loaded["actuals"]["dates"][-1] == np.datetime64(panel.index[-6].date())


def test_run_benchmark_rejects_unknown_models(settings, tmp_path):
    with pytest.raises(ValueError, match="unknown model"):
        bench.run_benchmark(["AAA"], ["nope"], settings, tmp_path)


def test_cli_report_only_scores_an_existing_directory(tmp_path):
    from pyquant.cli.app import app

    n, h = 80, 5
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=n).to_numpy(dtype="datetime64[D]")
    sigma = np.full(n, 0.01)
    _write(
        tmp_path / "res",
        "AAA",
        dates,
        rng.standard_normal((n, h)) * 0.01,
        ewma_fhs=_gaussian(sigma, h),
        historical=_gaussian(sigma * 2, h),
    )
    md = tmp_path / "report.md"
    result = CliRunner().invoke(
        app,
        ["benchmark", "--report-only", "--out", str(tmp_path / "res"), "--markdown", str(md)],
    )
    assert result.exit_code == 0, result.stdout
    assert "historical" in result.stdout
    assert "| historical |" in md.read_text()

    result = CliRunner().invoke(
        app, ["--format", "json", "benchmark", "--report-only", "--out", str(tmp_path / "res")]
    )
    payload = json.loads(result.stdout)
    assert payload["reference"] == "ewma_fhs"


def test_cli_benchmark_needs_symbols_unless_report_only(tmp_path):
    from pyquant.cli.app import app

    result = CliRunner().invoke(app, ["benchmark", "--out", str(tmp_path)])
    assert result.exit_code == 1
    assert "at least one symbol" in result.stdout
