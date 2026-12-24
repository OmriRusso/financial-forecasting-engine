import json

from fin_engine.config import RunConfig
from fin_engine.pipeline import run, save


def test_sample_pipeline_end_to_end(tmp_path):
    cfg = RunConfig(ticker="demo", source="sample", output_dir=tmp_path)
    result = run(cfg)
    assert set(result.metrics["model"]) == {
        "naive", "seasonal_naive_4", "moving_avg_4", "holt_linear",
        "holt_winters", "sarima", "ridge_lags", "ensemble_top3",
    }
    assert result.predictions.groupby("model").size().eq(cfg.test_size).all()
    assert len(result.ensemble_members) == 3
    assert result.metrics["RMSE"].is_monotonic_increasing
    assert result.predictions["period_end"].nunique() == cfg.test_size
    assert result.next_quarter["forecast"] > 0

    out = save(result)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["best_model"] == result.best_model
    assert "SYNTHETIC" in summary["notes"][0]
    for name in ("raw_fundamentals", "quarterly_panel", "features", "test_predictions", "metrics"):
        assert (out / f"{name}.csv").exists()


def test_next_period_end_handles_calendar_and_52_53_week_quarters():
    import pandas as pd

    from fin_engine.pipeline import next_period_end

    assert next_period_end(pd.Timestamp("2026-09-30")) == pd.Timestamp("2026-12-31")
    assert next_period_end(pd.Timestamp("2026-06-30")) == pd.Timestamp("2026-09-30")
    # Apple's fiscal Q4 2026 ended Saturday 2026-09-26; next quarter ends 2026-12-26.
    assert next_period_end(pd.Timestamp("2026-09-26")) == pd.Timestamp("2026-12-26")


def test_cli_explains_a_target_the_filings_cannot_provide(monkeypatch):
    """A company without the needed inputs gets a readable message, not a stack trace."""
    import pytest

    from fin_engine import cli

    def no_target(cfg):
        raise KeyError("Target 'free_cash_flow' not in panel columns ['revenue']")

    monkeypatch.setattr(cli, "run", no_target)
    with pytest.raises(SystemExit) as exc:
        cli.main(["DEMO", "--source", "sample", "--target", "free_cash_flow"])
    assert "no data for free_cash_flow" in str(exc.value)
