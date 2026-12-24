"""End-to-end run: ticker in -> data -> features -> models -> metrics -> artifacts.

Each stage is a plain function on DataFrames, so later layers (LLM filing analysis,
Excel export, UI) can call `run()` and consume the returned EngineResult.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fin_engine.config import RunConfig
from fin_engine.data import consensus as consensus_data
from fin_engine.data import guidance as guidance_data
from fin_engine.data import market, sample, sec_edgar
from fin_engine.data.cache import DataCache
from fin_engine.evaluation.backtest import walk_forward
from fin_engine.features.engineering import build_features
from fin_engine.features.normalize import to_quarterly_panel
from fin_engine.fiscal import FiscalCalendar
from fin_engine.models import default_ensemble, default_models
from fin_engine.models.guidance import GuidanceForecaster

log = logging.getLogger(__name__)

MARKET_COLS = ("px_return_q", "px_volatility_q")


@dataclass
class EngineResult:
    config: RunConfig
    raw_fundamentals: pd.DataFrame  # long audit table with source filings
    panel: pd.DataFrame  # clean quarterly panel incl. ratios and market context
    features: pd.DataFrame  # model matrix for the target
    predictions: pd.DataFrame  # walk-forward test predictions per model
    metrics: pd.DataFrame  # MAE / RMSE / MAPE per model, ranked
    next_quarter: dict = field(default_factory=dict)  # forecast beyond the data
    notes: list[str] = field(default_factory=list)
    data_sources: list[str] = field(default_factory=list)  # where each input came from (cache or download)
    ensemble_members: list[str] = field(default_factory=list)  # base models the ensemble averages now
    llm_summary: str = ""  # AI executive summary of the latest filing (fin_engine.analysis), shown in Excel
    fiscal: FiscalCalendar = field(default_factory=FiscalCalendar)  # names quarters the way the company does
    forecast_path: pd.DataFrame = field(default_factory=pd.DataFrame)  # horizon "year": every quarter to the end of next fiscal year
    fiscal_years: pd.DataFrame = field(default_factory=pd.DataFrame)  # horizon "year": reported + forecast total per fiscal year
    year_ahead: dict = field(default_factory=dict)  # horizon "year": backtest error of 4-quarter totals
    guidance: pd.DataFrame = field(default_factory=pd.DataFrame)  # management's revenue guidance per quarter
    consensus: dict = field(default_factory=dict)  # Yahoo Finance analyst estimates (fin_engine.data.consensus)
    comparison: pd.DataFrame = field(default_factory=pd.DataFrame)  # our forecast vs guidance vs consensus

    @property
    def best_model(self) -> str:
        return str(self.metrics.iloc[0]["model"])


def load_data(cfg: RunConfig, cache: DataCache | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fundamentals and prices for cfg.ticker. Live data goes through the disk cache."""
    if cfg.source == "sample":
        return sample.sample_fundamentals(), sample.sample_prices()
    if cfg.source != "live":
        raise ValueError(f"Unknown source {cfg.source!r} (use 'live' or 'sample')")
    cache = cache if cache is not None else DataCache(refresh=cfg.refresh)
    fundamentals = sec_edgar.fetch_fundamentals(cfg.ticker, cache)
    prices = market.fetch_prices(cfg.ticker, start=str(fundamentals["period_end"].min().date()), cache=cache)
    return fundamentals, prices


def load_extras(cfg: RunConfig, cache: DataCache | None = None) -> dict:
    """Optional inputs that only make sense for real revenue: management guidance and analyst consensus.

    Both are best effort: a problem leaves them empty and the forecast runs as before.
    """
    if cfg.source != "live" or cfg.target != "revenue":
        return {}
    cache = cache if cache is not None else DataCache(refresh=cfg.refresh)
    extras: dict = {"guidance": [], "consensus": {}}
    if cfg.use_guidance:
        try:
            extras["guidance"] = guidance_data.fetch_guidance(cfg.ticker, cache)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not read guidance for %s: %s", cfg.ticker, e)
    extras["consensus"] = consensus_data.fetch_revenue_consensus(cfg.ticker, cache)
    return extras


def build_panel(fundamentals: pd.DataFrame, prices: pd.DataFrame | None) -> pd.DataFrame:
    panel = to_quarterly_panel(fundamentals)
    if prices is not None and not prices.empty:
        mkt = market.quarterly_market_features(prices, panel.index.to_series()).set_index("period_end")
        panel = panel.join(mkt)
    return panel


def next_period_end(last: pd.Timestamp) -> pd.Timestamp:
    """Estimated end of the quarter after `last`.

    Calendar quarter-ends roll to the next calendar quarter-end. 52/53-week fiscal years
    (e.g. Apple ends quarters on the last Saturday: 2026-09-26) are *not* calendar
    quarter-ends, and QuarterEnd(1) would roll 2026-09-26 forward to 2026-09-30, i.e. the
    same quarter. Those advance by 13 weeks instead, the normal length of such a quarter.
    """
    if pd.offsets.QuarterEnd().is_on_offset(last):
        return last + pd.offsets.QuarterEnd(1)
    return last + pd.Timedelta(weeks=13)


def _with_next_quarter(panel: pd.DataFrame) -> pd.DataFrame:
    """Append an empty row for the quarter after the last one, to forecast into."""
    next_end = next_period_end(panel.index[-1])
    return pd.concat([panel, pd.DataFrame(index=pd.DatetimeIndex([next_end], name=panel.index.name))])


def run(
    cfg: RunConfig,
    fundamentals: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
    data_sources: list[str] | None = None,
    extras: dict | None = None,
) -> EngineResult:
    """Backtest every model and forecast ahead.

    `extras` (guidance, consensus) comes from load_extras; when the caller passes its own
    fundamentals it may pass extras too, otherwise they are left out.
    """
    if fundamentals is None:
        cache = DataCache(refresh=cfg.refresh)
        fundamentals, prices = load_data(cfg, cache)
        extras = load_extras(cfg, cache)
        data_sources = cache.summary()
    extras = extras or {}
    panel = build_panel(fundamentals, prices)
    cal = FiscalCalendar.from_fundamentals(fundamentals)
    notes = []
    if cfg.source == "sample":
        notes.append("SYNTHETIC sample data: numbers are generated, not real company results.")

    exog = tuple(c for c in MARKET_COLS if c in panel)
    feats_all = build_features(_with_next_quarter(panel), cfg.target, cfg.lags, cfg.rolling_windows, exog)
    future = feats_all[feats_all["y"].isna()].tail(1)
    feats = feats_all[feats_all["y"].notna()]
    if len(feats_all) - len(feats) > len(future):
        notes.append("Some quarters had no target value and were skipped.")

    models = default_models()
    guidance = pd.DataFrame()
    if cfg.target == "revenue" and extras.get("guidance"):
        ends = list(panel.index) + list(future.index)
        guidance = guidance_data.guidance_by_quarter(extras["guidance"], ends, panel[cfg.target])
        models += _guidance_models(guidance, feats, future, cfg.test_size, notes)
    ensemble = default_ensemble()
    predictions, metrics = walk_forward(feats, models, cfg.test_size, cfg.min_train_size, cfg.refit, ensemble)
    for m in models:
        if getattr(m, "fallback_reason", None):
            notes.append(f"{m.name}: {m.fallback_reason}; used the seasonal naive forecast instead.")

    cols = [c for c in feats.columns if c != "y"]
    by_name = {m.name: m for m in models}
    best_name = str(metrics.iloc[0]["model"])
    chosen = [by_name[n] for n in ensemble.members_] if best_name == ensemble.name else [by_name[best_name]]

    next_q = {}
    if not future.empty:

        def forecast(model) -> float:
            model.fit(feats["y"], feats[cols] if model.uses_features else None)
            return model.predict_next(feats["y"], future.iloc[0][cols])

        period = future.index[0]
        next_q = {"period_end": str(period.date()), "model": best_name, "fiscal_label": cal.long_label(period)}
        if best_name == ensemble.name:
            member_fc = {m.name: forecast(m) for m in chosen}
            next_q["forecast"] = float(np.mean(list(member_fc.values())))
            next_q["members"] = member_fc
        else:
            next_q["forecast"] = forecast(chosen[0])
        next_q["test_RMSE"] = float(metrics.iloc[0]["RMSE"])

    path, years, year_ahead = pd.DataFrame(), pd.DataFrame(), {}
    if cfg.horizon == "year" and not future.empty:
        # The best model one quarter ahead is not always the best four quarters ahead (a model
        # that extrapolates recent growth compounds it), so for the year view every model is
        # backtested on 4-quarter totals and the most accurate one makes the path.
        candidates = {m.name: [m] for m in models}
        candidates[ensemble.name] = [by_name[n] for n in ensemble.members_]
        scores = {name: _year_ahead_backtest(ms, panel, feats, cfg, exog) for name, ms in candidates.items()}
        scores = {k: v for k, v in scores.items() if v}
        if scores:
            year_name = min(scores, key=lambda k: scores[k]["MAPE_%"])
            year_ahead = {**scores[year_name], "model": year_name, "by_model": {k: v["MAPE_%"] for k, v in sorted(scores.items(), key=lambda kv: kv[1]["MAPE_%"])}}
        else:
            year_name = best_name
        steps = _steps_to_end_of_next_fiscal_year(cal, future.index[0])
        path = _path_of(candidates[year_name], panel, feats, cfg, exog, steps)
        path["fiscal_label"] = [cal.long_label(p) for p in path["period_end"]]
        path["model"] = year_name
        years = _fiscal_year_totals(cal, panel[cfg.target], path)
    elif cfg.horizon not in ("quarter", "year"):
        raise ValueError(f"Unknown horizon {cfg.horizon!r} (use 'quarter' or 'year')")

    consensus = extras.get("consensus") or {}
    comparison = _comparison(cal, next_q, path, years, guidance, consensus) if cfg.target == "revenue" else pd.DataFrame()

    return EngineResult(
        cfg,
        fundamentals,
        panel,
        feats,
        predictions,
        metrics,
        next_q,
        notes,
        list(data_sources or []),
        ensemble.members_,
        fiscal=cal,
        forecast_path=path,
        fiscal_years=years,
        year_ahead=year_ahead,
        guidance=guidance,
        consensus=consensus,
        comparison=comparison,
    )


# --------------------------------------------------------------------------- guidance
def _guidance_models(guidance: pd.DataFrame, feats: pd.DataFrame, future: pd.DataFrame, test_size: int, notes: list[str]) -> list:
    """The two guidance models, if the releases cover enough of the test window to score them fairly."""
    if guidance.empty:  # common (Apple, Microsoft guide only on the call); the app explains it next to the comparison
        return []
    mid = guidance.set_index("period_end")["mid"]
    test_q = feats.index[-test_size:]
    covered = int(pd.DatetimeIndex(test_q).isin(mid.index).sum())
    if covered < (test_size + 1) // 2:
        notes.append(f"Management guidance was found for only {covered} of {test_size} test quarters, too few to score it, so the guidance models were left out.")
        return []
    if covered < test_size:
        notes.append(f"Management guidance was found for {covered} of {test_size} test quarters; the guidance models used Holt-Winters for the others.")
    if not future.empty and future.index[0] not in mid.index:
        notes.append("The latest earnings release gives no revenue guidance for the next quarter, so the guidance models fall back to Holt-Winters for it.")
    return [GuidanceForecaster(mid, adjust=False), GuidanceForecaster(mid, adjust=True)]


# --------------------------------------------------------------------------- multi-quarter forecasts
def _steps_to_end_of_next_fiscal_year(cal: FiscalCalendar, first: pd.Timestamp) -> int:
    """Quarters from `first` (the next quarter) to the last quarter of the following fiscal year."""
    return (4 - cal.fiscal_quarter(first) + 1) + 4


def _recursive_path(model, panel: pd.DataFrame, feats: pd.DataFrame, cfg: RunConfig, exog: tuple, steps: int) -> list[tuple[pd.Timestamp, float]]:
    """Forecast `steps` quarters ahead, feeding each forecast back in as if it were the actual.

    The model is fitted once on `feats` (real data only). Market features for future quarters
    are unknown, so their last value is carried forward.
    """
    cols = [c for c in feats.columns if c != "y"]
    model.fit(feats["y"], feats[cols] if model.uses_features else None)
    ext = panel[[cfg.target, *exog]].copy()
    out = []
    for step in range(1, steps + 1):
        nxt = _with_next_quarter(ext)
        if exog:
            nxt[list(exog)] = nxt[list(exog)].ffill()
        fa = build_features(nxt, cfg.target, cfg.lags, cfg.rolling_windows, exog)
        row = fa.iloc[-1]
        hist = fa["y"].iloc[:-1].dropna()
        if hasattr(model, "predict_ahead"):  # guidance models: guidance only for the first step
            pred = float(model.predict_ahead(hist, row[cols], step))
        else:
            pred = float(model.predict_next(hist, row[cols]))
        out.append((fa.index[-1], pred))
        ext = nxt
        ext.loc[fa.index[-1], cfg.target] = pred
    return out


def _path_of(models: list, panel, feats, cfg, exog, steps) -> pd.DataFrame:
    """Forecast path of one model, or the average path of the ensemble members."""
    paths = [_recursive_path(m, panel, feats, cfg, exog, steps) for m in models]
    ends = [p for p, _ in paths[0]]
    values = np.mean([[v for _, v in path] for path in paths], axis=0)
    return pd.DataFrame({"period_end": ends, "forecast": values})


def _fiscal_year_totals(cal: FiscalCalendar, actual: pd.Series, path: pd.DataFrame) -> pd.DataFrame:
    """Per fiscal year touched by the path: reported quarters + forecast quarters = full-year total."""
    rows = []
    for fy in sorted({cal.fiscal_year(p) for p in path["period_end"]}):
        rep = actual[[cal.fiscal_year(p) == fy for p in actual.index]].dropna()
        fc = path[[cal.fiscal_year(p) == fy for p in path["period_end"]]]
        rows.append(
            {
                "fiscal_year": fy,
                "label": f"FY{fy}",
                "reported": float(rep.sum()),
                "reported_quarters": len(rep),
                "forecast": float(fc["forecast"].sum()),
                "forecast_quarters": len(fc),
                "total": float(rep.sum() + fc["forecast"].sum()),
                "complete": len(rep) + len(fc) == 4,
            }
        )
    return pd.DataFrame(rows)


def _year_ahead_backtest(models: list, panel, feats, cfg: RunConfig, exog, quarters: int = 4) -> dict:
    """How far off was a 4-quarter total forecast in the past?

    From every origin in the test window that still has 4 known quarters after it, refit on
    the quarters before the origin only, forecast 4 quarters ahead and compare the total with
    what was reported. Returns MAPE of the totals and the number of origins.
    """
    test_q = feats.index[-cfg.test_size :]
    errors = []
    for i, origin in enumerate(test_q):
        if i + quarters > len(test_q):
            break
        hist_feats = feats[feats.index < origin]
        hist_panel = panel[panel.index < origin]
        if len(hist_feats) < cfg.min_train_size:
            continue
        path = _path_of(models, hist_panel, hist_feats, cfg, exog, quarters)
        actual = feats["y"].reindex(path["period_end"])
        if actual.isna().any():
            continue
        errors.append(abs(actual.sum() - path["forecast"].sum()) / abs(actual.sum()) * 100)
    if not errors:
        return {}
    return {"MAPE_%": float(np.mean(errors)), "origins": len(errors), "quarters": quarters}


# --------------------------------------------------------------------------- consensus
def _comparison(cal, next_q: dict, path: pd.DataFrame, years: pd.DataFrame, guidance: pd.DataFrame, consensus: dict) -> pd.DataFrame:
    """One row per period we forecast: our number, management's guidance and the analyst consensus."""
    rows = []

    def add(period_label, kind, ours, cons_key, guide=None):
        c = consensus.get(cons_key) or {}
        avg = c.get("avg")
        rows.append(
            {
                "period": period_label,
                "kind": kind,
                "ours": ours,
                "guidance_low": guide[0] if guide else None,
                "guidance_high": guide[1] if guide else None,
                "consensus": avg,
                "consensus_low": c.get("low"),
                "consensus_high": c.get("high"),
                "analysts": c.get("analysts"),
                "gap_vs_consensus_%": (ours / avg - 1) * 100 if avg else None,
            }
        )

    if next_q:
        end = pd.Timestamp(next_q["period_end"])
        g = guidance[guidance["period_end"] == end] if not guidance.empty else pd.DataFrame()
        guide = (float(g["low"].iloc[0]), float(g["high"].iloc[0])) if not g.empty else None
        # In the year view the path model makes every number, so the table matches the year table.
        ours = float(path["forecast"].iloc[0]) if len(path) else next_q["forecast"]
        add(next_q["fiscal_label"], "quarter", ours, "0q", guide)
    if len(path) >= 2:
        add(path["fiscal_label"].iloc[1], "quarter", float(path["forecast"].iloc[1]), "+1q")
    if not years.empty:
        for key, (_, y) in zip(("0y", "+1y"), years.iterrows()):
            if y["complete"]:
                add(f"{y['label']} full year", "year", y["total"], key)
    return pd.DataFrame(rows)


def save(result: EngineResult) -> Path:
    """Write CSVs + a JSON summary. The Excel exporter (Priority 4) will read these same frames."""
    out = Path(result.config.output_dir) / result.config.ticker.upper() / result.config.target
    out.mkdir(parents=True, exist_ok=True)
    result.raw_fundamentals.to_csv(out / "raw_fundamentals.csv", index=False)
    result.panel.to_csv(out / "quarterly_panel.csv")
    result.features.to_csv(out / "features.csv")
    result.predictions.to_csv(out / "test_predictions.csv", index=False)
    result.metrics.to_csv(out / "metrics.csv", index=False)
    summary = {
        "ticker": result.config.ticker.upper(),
        "target": result.config.target,
        "source": result.config.source,
        "train_quarters": len(result.features) - result.config.test_size,
        "test_quarters": result.config.test_size,
        "test_window": [
            str(result.predictions["period_end"].min().date()),
            str(result.predictions["period_end"].max().date()),
        ],
        "best_model": result.best_model,
        "metrics": result.metrics.replace({np.nan: None}).to_dict(orient="records"),
        "next_quarter": result.next_quarter,
        "horizon": result.config.horizon,
        "forecast_path": result.forecast_path.assign(period_end=lambda d: d["period_end"].astype(str)).to_dict(orient="records") if not result.forecast_path.empty else [],
        "fiscal_years": result.fiscal_years.to_dict(orient="records"),
        "year_ahead_backtest": result.year_ahead,
        "comparison": result.comparison.replace({np.nan: None}).to_dict(orient="records"),
        "notes": result.notes,
        "data_sources": result.data_sources,
        "ensemble_members": result.ensemble_members,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return out
