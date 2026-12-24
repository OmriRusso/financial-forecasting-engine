"""Streamlit web UI for the Financial Forecasting Engine.

Run from the project folder:
    streamlit run app.py

Type a ticker, pick what to forecast, press Run. The page shows the model ranking
(MAE / RMSE out-of-sample), actual vs forecast, the next-quarter forecast and an
Excel download, plus an AI reading of the latest 10-Q/10-K (Filing analysis tab). All
the work is done by `fin_engine.pipeline.run` and `fin_engine.analysis`; this file only
lays out their results.
"""

from __future__ import annotations

import hmac
import html
import os
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Let `streamlit run app.py` work even if the package was not pip-installed.
sys.path.insert(0, str(Path(__file__).parent / "src"))


def load_streamlit_secrets() -> None:
    """On Streamlit Community Cloud the private settings (SEC contact, API key, owner password,
    limits) are typed into the app's Secrets box. Copy them into the environment before the
    engine is imported, so they work exactly like the .env file does on your own computer."""
    try:
        values = dict(st.secrets)
    except Exception:  # no secrets file: running locally with .env
        return
    for k, v in values.items():
        if isinstance(v, (str, int, float)) and not os.environ.get(k):
            os.environ[k] = str(v)


load_streamlit_secrets()


def drop_outdated_engine() -> None:
    """Streamlit Community Cloud updates the files without restarting Python. If nobody has the app
    open at that moment, the new app.py then runs with the old engine still in memory. Forget
    an engine that was loaded before its files last changed, so the imports below read them again."""
    engine = sys.modules.get("fin_engine")
    if engine is None:
        return
    changed = max(f.stat().st_mtime for f in Path(__file__).parent.glob("src/fin_engine/**/*.py"))
    if getattr(engine, "LOADED_AT", 0) < changed:
        for name in [m for m in sys.modules if m == "fin_engine" or m.startswith("fin_engine.")]:
            sys.modules.pop(name, None)


drop_outdated_engine()

from fin_engine import config  # noqa: E402
from fin_engine.analysis.llm import (  # noqa: E402
    Analysis,
    FilingAnalyst,
    LimitReached,
    LLMError,
    ServiceUnavailable,
    engine_context,
    estimate_cost,
    llm_available,
)
from fin_engine.analysis.spending import SpendingTracker  # noqa: E402
from fin_engine.analysis.peers import COLUMNS as PEER_COLUMNS, peer_table, suggested_peers, table_as_text  # noqa: E402
from fin_engine.cli import TARGETS  # noqa: E402
from fin_engine.config import RunConfig, save_sec_contact  # noqa: E402
from fin_engine.data import market, news, sample, sec_edgar  # noqa: E402
from fin_engine.data.cache import DataCache  # noqa: E402
from fin_engine.data.filings import SECTION_TITLES, Filing, latest_filing, load_sections, previous_filing  # noqa: E402
from fin_engine.data.reported import reported_figures  # noqa: E402
from fin_engine.data.sec_edgar import DataAccessError  # noqa: E402
from fin_engine.pipeline import EngineResult, load_data, load_extras, run  # noqa: E402
from fin_engine.report.excel import RATIO_TARGETS, export_workbook  # noqa: E402

TARGET_LABELS = {
    "revenue": "Revenue",
    "net_income": "Net income",
    "operating_income": "Operating income",
    "operating_cash_flow": "Operating cash flow",
    "free_cash_flow": "Free cash flow",
    "operating_margin": "Operating margin",
    "net_margin": "Net margin",
    "fcf_margin": "FCF margin",
}
MODEL_LABELS = {
    "naive": "Naive (last quarter)",
    "seasonal_naive_4": "Seasonal naive (same quarter last year)",
    "moving_avg_4": "Moving average (4 quarters)",
    "holt_linear": "Holt linear trend",
    "holt_winters": "Holt-Winters (trend + seasonality)",
    "sarima": "SARIMA (seasonal ARIMA)",
    "ridge_lags": "Ridge regression on lags",
    "ensemble_top3": "Ensemble (average of best 3)",
    "guidance_midpoint": "Management guidance (midpoint)",
    "guidance_adjusted": "Guidance x typical beat",
}

SHORT_LABELS = {
    "naive": "Naive",
    "seasonal_naive_4": "Seasonal naive",
    "moving_avg_4": "Moving average",
    "holt_linear": "Holt trend",
    "holt_winters": "Holt-Winters",
    "sarima": "SARIMA",
    "ridge_lags": "Ridge on lags",
    "ensemble_top3": "Ensemble (top 3)",
    "guidance_midpoint": "Guidance midpoint",
    "guidance_adjusted": "Guidance x beat",
}
HORIZONS = {"Next quarter": "quarter", "Next year (to the end of next fiscal year)": "year"}

st.set_page_config(page_title="Financial Forecasting Engine", page_icon=":material/monitoring:", layout="wide")

# Colours and fonts live in .streamlit/config.toml (light and dark themes). The few rules
# below style what the theme can't reach, using only colours that read well in both themes.
ACCENT_UP, ACCENT_DOWN, FORECAST_AHEAD = "#10B981", "#EF4444", "#F59E0B"
ACTUAL_LINE = "#3B82F6"
MODEL_LINES = ["#E8590C", "#0D9488", "#8B5CF6", "#DB2777", "#64748B", "#CA8A04", "#0891B2", "#65A30D", "#BE185D", "#A16207"]
LOGO = Path(__file__).parent / "assets" / "logo.svg"

# Dark is the default look. Streamlit itself follows the visitor's computer setting, so on a
# browser's first visit this stores "Dark" the same way the app's own Settings menu does, then
# reloads once. A visitor who picks Light in Settings keeps Light. If a future
# Streamlit version stores the choice differently, the app simply follows the computer setting.
st.html(
    """<script>
    (function () {
      try {
        const key = `stActiveTheme-${window.location.pathname}-v2`;
        if (!localStorage.getItem("fe-dark-default")) {
          localStorage.setItem("fe-dark-default", "1");  // only ever done once per browser
          if (localStorage.getItem("fe-dark-default") && localStorage.getItem(key) !== JSON.stringify("Dark")) {
            localStorage.setItem(key, JSON.stringify("Dark"));
            window.location.reload();
          }
        }
      } catch (e) { /* storage blocked: keep Streamlit's default */ }
    })();
    </script>""",
    unsafe_allow_javascript=True,
)
st.logo(str(LOGO), size="large")
st.html(
    """<style>
    [data-testid="stAppDeployButton"] {display: none;}
    .block-container {padding-top: 3.6rem; max-width: 1320px;}
    [data-testid="stMetricValue"] {font-family: "JetBrains Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; letter-spacing: -0.02em;}
    [data-testid="stMetricLabel"] p {font-size: 0.8rem; opacity: 0.78;}
    [data-testid="stTabs"] [data-baseweb="tab-list"] button p {font-weight: 500;}
    /* Headline numbers: wrap to 2 x 2 (or one per row) when the page is narrow, instead of cutting them off. */
    .st-key-headline [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
    .st-key-headline [data-testid="stColumn"] {flex: 1 1 13rem; min-width: min(13rem, 100%);}
    [data-testid="stMetricLabel"] p, [data-testid="stMetricDelta"] p, [data-testid="stMetricDelta"] div {white-space: normal; overflow: visible;}
    .fe-brand {display: flex; align-items: center; gap: 0.65rem;}
    .fe-brand b {font-family: "Space Grotesk", sans-serif; font-size: 1.08rem; letter-spacing: 0.01em;}
    .fe-eyebrow {font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; opacity: 0.68; margin: 0;}
    .fe-hero {margin: 0.2rem 0 0.1rem;}
    .fe-hero h2 {font-family: "Space Grotesk", sans-serif; font-weight: 600; font-size: 2.1rem; letter-spacing: -0.02em; margin: 0.15rem 0 0; padding: 0;}
    .fe-hero h2 span {opacity: 0.55; font-weight: 500;}
    .fe-hero p {opacity: 0.72; margin: 0.3rem 0 0; max-width: 60rem;}
    </style>"""
)


# ----------------------------------------------------------------------------- helpers
def fmt_value(v: float, target: str) -> str:
    """Human-readable number: 12.3% for margins, $94.9B / $812.4M for amounts."""
    if v is None or pd.isna(v):
        return "n/a"
    if target in RATIO_TARGETS:
        return f"{v:.1%}"
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.1f}M"
    return f"{sign}${a:,.0f}"


def scale_for(target: str, values: pd.Series) -> tuple[float, str]:
    """Divisor and axis label so charts show 94.9 (USD bn) instead of 94,900,000,000."""
    if target in RATIO_TARGETS:
        return 0.01, "%"  # 0.25 -> 25
    m = float(values.abs().max())
    if m >= 1e9:
        return 1e9, "USD bn"
    if m >= 1e6:
        return 1e6, "USD m"
    return 1.0, "USD"


# Two cache layers sit on top of the engine's disk cache (fin_engine/data/cache.py):
# 1. load_inputs keeps each ticker's downloaded data in memory, so switching the metric
#    or test size for the same ticker never touches the disk or the network.
# 2. run_engine keeps each finished result, so repeating an exact run is instant.
@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def load_inputs(ticker: str, source: str, user_agent: str, _refresh: bool = False):
    """Fundamentals, prices and where they came from. `_refresh` is not part of the cache key."""
    if user_agent:
        sec_edgar.SEC_USER_AGENT = user_agent  # used for SEC requests in this process
    cfg = RunConfig(ticker=ticker, source=source, refresh=_refresh)
    cache = DataCache(refresh=_refresh)
    fundamentals, prices = load_data(cfg, cache)
    return fundamentals, prices, cache.summary()


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def load_revenue_extras(ticker: str, source: str, user_agent: str, _refresh: bool = False):
    """Management guidance (SEC earnings releases) and analyst consensus (Yahoo) for revenue."""
    if user_agent:
        sec_edgar.SEC_USER_AGENT = user_agent
    cfg = RunConfig(ticker=ticker, source=source, target="revenue", refresh=_refresh)
    cache = DataCache(refresh=_refresh)
    return load_extras(cfg, cache), cache.summary()


@st.cache_data(show_spinner=False, ttl=3600, max_entries=200)
def run_engine(
    ticker: str, target: str, test_size: int, source: str, refit: bool, user_agent: str, horizon: str = "quarter", _refresh: bool = False
) -> EngineResult:
    """Cached per input, so re-opening the same ticker and metric is instant."""
    fundamentals, prices, sources = load_inputs(ticker, source, user_agent, _refresh)
    extras = {}
    if target == "revenue" and source == "live":
        extras, extra_sources = load_revenue_extras(ticker, source, user_agent, _refresh)
        sources = list(sources) + [x for x in extra_sources if x not in sources]
    cfg = RunConfig(ticker=ticker, target=target, test_size=test_size, source=source, refit=refit, horizon=horizon)
    return run(cfg, fundamentals, prices, sources, extras)


@st.cache_data(show_spinner=False)
def excel_bytes(_result: EngineResult, key: tuple) -> bytes:
    """Build the two-tab workbook in a temp folder and return its bytes. `key` drives the cache."""
    with tempfile.TemporaryDirectory() as tmp:
        path = export_workbook(_result, Path(tmp) / "report.xlsx")
        return path.read_bytes()


def chart(result: EngineResult, models_shown: list[str]) -> alt.Chart:
    target = result.config.target
    div, unit = scale_for(target, result.features["y"])
    history = result.features["y"].rename("value").reset_index()
    history.columns = ["period_end", "value"]
    history["series"] = "Actual"

    preds = result.predictions[result.predictions["model"].isin(models_shown)]
    preds = preds.rename(columns={"predicted": "value"})[["period_end", "value", "model"]]
    preds["series"] = preds["model"].map(lambda m: f"Forecast: {MODEL_LABELS.get(m, m)}")

    frames = [history[["period_end", "value", "series"]], preds[["period_end", "value", "series"]]]
    nq = result.next_quarter
    path = result.forecast_path
    if not path.empty:
        ahead = path.rename(columns={"forecast": "value"})[["period_end", "value"]].copy()
        ahead["series"] = "Forecast ahead"
        frames.append(ahead)
    elif nq:
        frames.append(
            pd.DataFrame(
                {
                    "period_end": [pd.Timestamp(nq["period_end"])],
                    "value": [nq["forecast"]],
                    "series": ["Next quarter forecast"],
                }
            )
        )
    data = pd.concat(frames, ignore_index=True)
    data["shown"] = data["value"] / div
    data["label"] = data["value"].map(lambda v: fmt_value(v, target))

    test_start = result.predictions["period_end"].min()
    band = (
        alt.Chart(pd.DataFrame({"start": [test_start], "end": [data["period_end"].max()]}))
        .mark_rect(color="#94A3B8", opacity=0.12)
        .encode(x="start:T", x2="end:T")
    )
    band_label = (
        alt.Chart(pd.DataFrame({"x": [test_start], "text": ["Test window"]}))
        .mark_text(align="left", baseline="middle", dx=6, color="#7C8AA0", fontSize=11)
        .encode(x="x:T", text="text:N", y=alt.value(14))
    )
    ahead_series = "Forecast ahead" if not path.empty else "Next quarter forecast"
    series_order = ["Actual"] + sorted(s for s in data["series"].unique() if s.startswith("Forecast:")) + [ahead_series]
    palette = [ACTUAL_LINE] + MODEL_LINES[: len(series_order) - 2] + [FORECAST_AHEAD]
    color = alt.Color("series:N", title=None, scale=alt.Scale(domain=series_order, range=palette), legend=alt.Legend(orient="bottom", labelLimit=320))
    data["quarter"] = data["period_end"].map(result.fiscal.long_label)
    tooltip = [alt.Tooltip("quarter:N", title="Quarter"), alt.Tooltip("series:N", title="Series"), alt.Tooltip("label:N", title="Value")]

    lines = (
        alt.Chart(data[~data["series"].isin(["Next quarter forecast", "Forecast ahead"])])
        .mark_line(point=alt.OverlayMarkDef(size=30))
        .encode(
            x=alt.X("period_end:T", title=None),
            y=alt.Y("shown:Q", title=unit, scale=alt.Scale(zero=False)),
            color=color,
            strokeDash=alt.condition(alt.datum.series == "Actual", alt.value([1, 0]), alt.value([5, 3])),
            tooltip=tooltip,
        )
    )
    nxt = (
        alt.Chart(data[data["series"] == ahead_series])
        .mark_line(point=alt.OverlayMarkDef(shape="diamond", size=140, filled=True), strokeDash=[2, 2])
        .encode(x="period_end:T", y="shown:Q", color=color, tooltip=tooltip)
    )
    return (band + band_label + lines + nxt).properties(height=420)


# ----------------------------------------------------------------------------- vs Wall Street
def range_text(lo, hi) -> str:
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return "–"
    return fmt_value(lo, "revenue") if abs(hi - lo) < 1 else f"{fmt_value(lo, 'revenue')} – {fmt_value(hi, 'revenue')}"


def comparison_section(result: EngineResult, source: str) -> None:
    """Our forecast next to management's guidance and the Wall Street consensus."""
    st.markdown("##### How our forecast compares with Wall Street")
    if result.config.target != "revenue":
        st.caption("Analyst estimates and company guidance are published for revenue, so this comparison appears when you forecast **Revenue**.")
        return
    if source != "live":
        st.caption("The comparison with analyst estimates needs **Live** data.")
        return
    comp = result.comparison
    if comp.empty:
        st.caption("No forecast to compare yet.")
        return
    has_consensus = comp["consensus"].notna().any()
    table = pd.DataFrame(
        {
            "Period": comp["period"],
            "Our forecast": comp["ours"].map(lambda v: fmt_value(v, "revenue")),
            "Company guidance": [range_text(lo, hi) for lo, hi in zip(comp["guidance_low"], comp["guidance_high"])],
            "Wall Street consensus": comp["consensus"].map(lambda v: fmt_value(v, "revenue") if pd.notna(v) else "–"),
            "Analyst range": [range_text(lo, hi) for lo, hi in zip(comp["consensus_low"], comp["consensus_high"])],
            "Analysts": comp["analysts"].map(lambda v: f"{int(v)}" if pd.notna(v) else "–"),
            "Ours vs consensus": comp["gap_vs_consensus_%"].map(lambda v: f"{v:+.1f}%" if pd.notna(v) else "–"),
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    notes = [
        f"Quarters are named the way {result.config.ticker.upper()} names them"
        + ("" if result.fiscal.is_calendar else f" (its fiscal year ends in {pd.Timestamp(2000, result.fiscal.end_month, 1):%B})")
        + ", like TipRanks and Yahoo Finance do."
    ]
    if has_consensus:
        notes.append("Consensus = the average analyst estimate on Yahoo Finance. Analysts also use management's comments and industry checks, so a gap is information, not automatically an error.")
    else:
        notes.append("Yahoo Finance's analyst estimates could not be loaded right now.")
    if result.guidance.empty:
        notes.append("No revenue guidance was found in the company's earnings press releases (Apple and Microsoft, for example, give it only on the earnings call).")
    st.caption(" ".join(notes))


def year_section(result: EngineResult) -> None:
    """Horizon 'year': the quarter-by-quarter path and the fiscal-year totals."""
    path, years = result.forecast_path, result.fiscal_years
    if path.empty:
        return
    target = result.config.target
    model = path["model"].iloc[0] if "model" in path else ""
    st.markdown("##### Next year, quarter by quarter")
    left, right = st.columns([1.3, 1])
    with left:
        st.dataframe(
            pd.DataFrame({"Quarter": path["fiscal_label"], "Forecast": path["forecast"].map(lambda v: fmt_value(v, target))}),
            hide_index=True,
            width="stretch",
        )
    with right:
        if not years.empty and target not in RATIO_TARGETS:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Fiscal year": years["label"],
                        "Reported so far": [f"{fmt_value(r, target)} ({n}Q)" if n else "–" for r, n in zip(years["reported"], years["reported_quarters"])],
                        "Forecast": [f"{fmt_value(f, target)} ({n}Q)" for f, n in zip(years["forecast"], years["forecast_quarters"])],
                        "Full year": years["total"].map(lambda v: fmt_value(v, target)),
                    }
                ),
                hide_index=True,
                width="stretch",
            )
    ya = result.year_ahead
    msg = f"Made by **{MODEL_LABELS.get(model, model)}**, the model whose 4-quarter totals were closest to the reported ones in the backtest"
    if ya:
        msg += f" (average miss {ya['MAPE_%']:.1f}% over {ya['origins']} tests)"
    st.caption(msg + ". Each quarter's forecast feeds the next one, so uncertainty grows with distance: treat the second year as a rough guide.")


# ----------------------------------------------------------------------------- share price
PRICE_RANGES = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366}


@st.cache_data(show_spinner=False, ttl=60, max_entries=50)
def get_share_price(ticker: str, source: str) -> tuple[pd.DataFrame, dict]:
    """Last year of daily prices plus a snapshot. Kept for one minute, so the panel stays current."""
    if source == "sample":
        prices = sample.sample_prices().iloc[-260:]
    else:
        prices = market.fetch_recent_prices(ticker, period="1y")
    return prices, market.price_snapshot(prices)


def money(v: float, currency: str) -> str:
    return f"${v:,.2f}" if currency == "USD" else f"{v:,.2f} {currency}"


@st.fragment(run_every=60)
def share_price_panel(ticker: str, source: str) -> None:
    """Share price, day change, 52-week range and a price chart. Refreshes itself every minute."""
    try:
        prices, snap = get_share_price(ticker, source)
    except Exception as e:  # the forecast still works without a price, so only warn
        st.warning(f"Share price for {ticker} is not available right now ({e}).")
        return
    cur = snap["currency"]
    left, right = st.columns([1, 2.4], vertical_alignment="center")
    with left:
        label = "Share price (synthetic)" if source == "sample" else f"{ticker} share price"
        st.metric(
            label,
            money(snap["price"], cur),
            delta=f"{snap['change']:+,.2f} ({snap['change_pct']:+.2f}%) today",
        )
        st.caption(
            f"52-week range: {money(snap['low_52w'], cur)} to {money(snap['high_52w'], cur)}  \n"
            + ("Live price from Yahoo Finance" if snap["live"] else f"Last close, {snap['as_of']:%d %b %Y}")
            + f" · updated {pd.Timestamp.now():%H:%M}"
        )
    with right:
        span = st.segmented_control("Range", list(PRICE_RANGES), default="6M", key="price_range", label_visibility="collapsed") or "6M"
        data = prices["close"].reset_index()
        data.columns = ["date", "close"]
        data = data[data["date"] >= data["date"].max() - pd.Timedelta(days=PRICE_RANGES[span])]
        up = data["close"].iloc[-1] >= data["close"].iloc[0]
        color = ACCENT_UP if up else ACCENT_DOWN
        lo, hi = float(data["close"].min()), float(data["close"].max())
        pad = (hi - lo) * 0.1 or hi * 0.02
        base = alt.Chart(data).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("close:Q", title=None, scale=alt.Scale(domain=[lo - pad, hi + pad], clamp=True), axis=alt.Axis(format="$,.0f" if cur == "USD" else ",.0f")),
            tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("close:Q", title="Close", format=",.2f")],
        )
        area = base.mark_area(clip=True, color=color, opacity=0.12, line={"color": color, "strokeWidth": 2})
        st.altair_chart(area.properties(height=170), width="stretch")


# ----------------------------------------------------------------------------- news
@st.cache_data(show_spinner=False, ttl=15 * 60, max_entries=50)
def get_news(ticker: str, user_agent: str):
    """Latest article per source. Kept 15 minutes, so switching tabs or metrics is instant."""
    company = None
    try:
        if user_agent:
            sec_edgar.SEC_USER_AGENT = user_agent
        company = sec_edgar.company_title(ticker, DataCache())
    except Exception:  # the name only sharpens the WSJ / Barron's search; the ticker works too
        pass
    cards, problems = news.latest_by_source(ticker, company)
    return company, cards, problems


def md_safe(text: str) -> str:
    """Headlines often hold '$' (Streamlit reads $...$ as maths) or brackets (break links)."""
    return text.replace("\\", "\\\\").replace("$", "\\$").replace("[", "\\[").replace("]", "\\]").replace("*", "\\*")


def plain_dollars(text: str) -> str:
    """Keep Markdown but show '$' as a dollar sign (Streamlit reads "$1 ... $2" as maths)."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def ago(ts: pd.Timestamp) -> str:
    mins = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
    if mins < 60:
        return f"{max(int(mins), 1)} min ago"
    if mins < 48 * 60:
        return f"{int(mins // 60)} h ago"
    return f"{int(mins // 1440)} days ago"


def news_tab(ticker: str, source: str, user_agent: str) -> None:
    if source != "live":
        st.info("News is about a real company, so it needs **Live** data. Switch the Data option in the sidebar and press Run.")
        return
    top = st.columns([4, 1], vertical_alignment="center")
    top[0].caption("The newest article about the company from each source in the last 30 days. Each bullet is the publisher's own summary, not written by AI.")
    if top[1].button("Check again", key="news_refresh", width="stretch", icon=":material/refresh:"):
        get_news.clear()
    with st.spinner("Looking for the latest articles..."):
        company, cards, problems = get_news(ticker, user_agent)
    cols = st.columns(3)
    for col, src in zip(cols, news.SOURCES):
        with col, st.container(border=True):
            st.markdown(f"**{src}**")
            a = cards.get(src)
            if a is None:
                unreachable = all(f in problems for f in news.CARD_FEEDS[src])
                st.caption(
                    f"Could not reach {src} right now. Try **Check again** in a minute."
                    if unreachable
                    else f"No {src} article about {company or ticker} in the last 30 days."
                )
                continue
            title = md_safe(a.title)
            st.markdown(f"**[{title}]({a.url})**" if a.url else f"**{title}**")
            meta = [a.publisher if a.publisher != src else None, f"{a.published.tz_convert(None):%d %b %Y}", ago(a.published)]
            st.caption(" · ".join(m for m in meta if m))
            if a.bullet:
                st.markdown(f"- {md_safe(a.bullet)}")
            else:
                st.caption("The publisher gives no free summary for this article; open it to read more.")
    if problems:
        with st.expander("Sources that did not answer"):
            for k, v in problems.items():
                st.caption(f"{k}: {v}")


# ----------------------------------------------------------------------------- filing analysis
FILING_CHOICES = {"Latest 10-Q or 10-K": None, "Latest annual report (10-K)": "10-K"}


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def get_filings(ticker: str, form: str | None, user_agent: str) -> tuple[Filing, Filing | None]:
    """The chosen filing and the one before it (same form), with their key sections."""
    if user_agent:
        sec_edgar.SEC_USER_AGENT = user_agent
    cache = DataCache()
    current = load_sections(latest_filing(ticker, form, cache), cache)
    prev = previous_filing(current, cache)
    if prev is not None:
        try:
            prev = load_sections(prev, cache)
        except ValueError:
            prev = None
    return current, prev


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def get_peer_table(tickers: tuple[str, ...], user_agent: str):
    if user_agent:
        sec_edgar.SEC_USER_AGENT = user_agent
    return peer_table(list(tickers), DataCache())


def show_peer_table(table: pd.DataFrame) -> None:
    shown = pd.DataFrame(index=table.index)
    for col, label in PEER_COLUMNS.items():
        if col == "latest_quarter_end":
            shown[label] = table[col]
        elif col.endswith(("_yoy", "margin_ttm")):
            shown[label] = table[col].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1%}")
        else:
            shown[label] = table[col].map(lambda v: fmt_value(v, "revenue"))
    st.dataframe(shown, width="stretch")


def show_analysis(a: Analysis) -> None:
    st.markdown(plain_dollars(a.text))
    if a.truncated:
        st.warning("The answer hit the length limit and may be cut short.")
    if a.quotes:
        with st.expander(f"Quotes and figures from the filing ({len(a.quotes)})"):
            for i, q in enumerate(a.quotes, 1):
                st.markdown(f"**[{i}]** “{plain_dollars(q.text)}”  \n<small>{q.source}</small>", unsafe_allow_html=True)
    if is_owner():
        cost = "saved answer, no new cost" if a.from_cache else f"cost about ${a.cost_usd:.2f}"
        st.caption(f"Written by {a.model} · {cost}. AI can make mistakes: check the quotes against the filing.")
    else:
        st.caption(f"Written by AI ({a.model}). AI can make mistakes: check the quotes against the filing.")


VISITOR_LIMIT_MESSAGE = "You've reached today's number of AI analyses. Please come back tomorrow."
VISITOR_UNAVAILABLE_MESSAGE = "AI analysis isn't available right now. Please try again later."


def run_ai(label: str, fn):
    """Run one AI task with a spinner; show a readable error instead of a stack trace.

    Problems that are the owner's to fix (key, credit, limits) are explained to the owner only;
    visitors get a short, neutral message.
    """
    with st.spinner(label):
        try:
            out = fn()
        except ServiceUnavailable as e:
            if is_owner():
                st.error(str(e))
            elif isinstance(e, LimitReached):
                st.info(VISITOR_LIMIT_MESSAGE)
            else:
                st.info(VISITOR_UNAVAILABLE_MESSAGE)
            return None
        except (LLMError, DataAccessError, ValueError) as e:
            st.error(str(e))
            return None
        except Exception as e:  # unexpected: keep the page alive
            st.error(f"The AI analysis failed: {e}" if is_owner() else "The AI analysis failed. Please try again later.")
            return None
    if isinstance(out, Analysis) and not out.from_cache:
        st.session_state["ai_paid"] = st.session_state.get("ai_paid", 0) + 1  # this visitor's paid analyses
    return out


def analyst() -> FilingAnalyst:
    """The owner is never limited. A visitor's paid analyses stop at the site's daily limit
    (shared by all visitors) or at their own per-visitor limit, whichever comes first.
    Saved answers are free and always served."""
    if is_owner():
        return FilingAnalyst()
    today = SpendingTracker().status().today
    mine_left = max(config.ai_per_visitor_limit() - st.session_state.get("ai_paid", 0), 0)
    return FilingAnalyst(spending=SpendingTracker(daily_limit=min(config.ai_daily_limit(), today + mine_left)))


def cost_note(chars: int | None, docs_factor: float = 1.0, output_tokens: int = 3000) -> str:
    """Shown next to each AI button: nothing runs (or costs) until the button is pressed."""
    if not is_owner():
        return "Runs only when you press the button."
    if chars is None:
        return "Runs only when you press the button. Estimated cost: about 5 to 50 cents, depending on the filing's length."
    cost = estimate_cost({"cache_creation_input_tokens": int(chars * docs_factor / 4), "output_tokens": output_tokens})
    return f"Runs only when you press the button. Estimated cost: about ${max(cost, 0.01):.2f}."


def filing_tab(result: EngineResult, ticker: str, source: str, user_agent: str, params: tuple) -> None:
    if source != "live":
        st.info("Filing analysis reads the company's real 10-Q and 10-K filings, so it needs **Live** data. Switch the Data option in the sidebar and press Run.")
        return
    owner = is_owner()
    has_key = llm_available()
    if not has_key:
        if owner:
            st.info(
                "The AI analysis needs an Anthropic API key. Get one at console.anthropic.com, then in the Terminal run "
                "`fin-engine --set-api-key`, paste the key, and restart the app. The peer numbers below work without a key."
            )
        else:
            st.info("AI analysis isn't available right now. The peer comparison numbers below still work.")
    if has_key and SpendingTracker().status().level == "blocked":
        has_key = False  # limit reached: every AI button is greyed out (owner: message at the bottom)
        if not owner:
            st.info("AI analysis isn't available right now. The peer comparison numbers below still work.")
    choice = st.radio("Filing", list(FILING_CHOICES), horizontal=True, key="filing_choice")
    form = FILING_CHOICES[choice]
    store = st.session_state.setdefault("ai_results", {})
    fkey = (ticker, choice)

    def filings():
        return get_filings(ticker, form, user_agent)

    chars = prev_chars = None  # known once the filing has been loaded by a first button press
    if fkey in store.get("_loaded", set()):
        current, prev = filings()
        chars = sum(len(v) for v in current.sections.values())
        prev_chars = chars + (sum(len(v) for v in prev.sections.values()) if prev else 0)
        sizes = " · ".join(f"{SECTION_TITLES[k]} ({len(v) // 1000}k characters)" for k, v in current.sections.items())
        st.caption(f"[{current.label}, filed {current.filing_date}]({current.url}) · Sections read: {sizes}")

    def mark_loaded():
        store.setdefault("_loaded", set()).add(fkey)

    sub_sum, sub_chg, sub_peer, sub_qa = st.tabs(["Executive summary", "What changed", "Peer comparison", "Ask the filing"])
    with sub_sum:
        st.write("Main results, risks and outlook from the filing, related to this forecast.")
        st.caption(cost_note(chars))
        if st.button("Summarize filing", key="btn_summary", disabled=not has_key, type="primary"):
            def go():
                current, _ = filings()
                mark_loaded()
                return analyst().summarize(current, engine_context(result), reported_figures(current, DataCache()))
            a = run_ai("Reading the filing and writing the summary (about a minute)...", go)
            if a:
                store[(fkey, "summary", params)] = a
        a = store.get((fkey, "summary", params))
        if a:
            show_analysis(a)
            st.caption("This summary is also in the Excel report's Dashboard (download below).")

    with sub_chg:
        st.write("What is new compared with the previous filing of the same type: risks, results drivers and outlook.")
        st.caption(cost_note(prev_chars) if prev_chars else cost_note(None).replace("5 to 50", "10 to 90"))
        if st.button("Compare with previous filing", key="btn_changes", disabled=not has_key, type="primary"):
            def go():
                current, prev = filings()
                mark_loaded()
                if prev is None:
                    raise ValueError("No earlier filing of the same type was found to compare with.")
                return analyst().material_changes(current, prev)
            a = run_ai("Comparing the two filings (about a minute)...", go)
            if a:
                store[(fkey, "changes")] = a
        a = store.get((fkey, "changes"))
        if a:
            show_analysis(a)

    with sub_peer:
        default = ", ".join(suggested_peers(ticker))
        peers_text = st.text_input("Peers (tickers, comma separated)", value=default, key=f"peers_{ticker}", placeholder="e.g. MSFT, GOOGL")
        tickers = tuple([ticker] + [t.strip().upper() for t in peers_text.split(",") if t.strip() and t.strip().upper() != ticker])
        if st.button("Compare with peers", key="btn_peers", type="primary"):
            store[(ticker, "peer_tickers")] = tickers
        chosen = store.get((ticker, "peer_tickers"))
        if chosen:
            loaded = run_ai("Loading peers' SEC data...", lambda: get_peer_table(chosen, user_agent))
            if loaded:
                table, problems = loaded
                for msg in problems:
                    st.warning(f"Skipped {msg}")
                show_peer_table(table)
                st.caption("Computed by the engine from each company's SEC filings. Last-12-months figures sum the latest 4 quarters, which evens out different fiscal calendars.")
                if has_key and len(table) > 1:
                    st.caption("Runs only when you press the button." + (" Estimated cost: about 2 to 5 cents." if owner else ""))
                    if st.button("Explain the comparison with AI", key="btn_peer_ai", disabled=not has_key):
                        a = run_ai("Writing the peer comparison...", lambda: analyst().compare_peers(ticker, table_as_text(table), engine_context(result)))
                        if a:
                            store[(chosen, "peers_ai", params)] = a
                    a = store.get((chosen, "peers_ai", params))
                    if a:
                        show_analysis(a)

    with sub_qa:
        st.write("Ask anything about the filing. The answer quotes the filing so you can check it.")
        with st.form("qa_form", clear_on_submit=False):
            question = st.text_input("Your question", placeholder=f"e.g. What did {ticker} say about China?")
            asked = st.form_submit_button("Ask", disabled=not has_key, type="primary")
        st.caption(cost_note(chars, output_tokens=1500) + (" A question asked again on the same filing is free (saved answer)." if owner else ""))
        if asked and question.strip():
            def go():
                current, _ = filings()
                mark_loaded()
                return analyst().ask(current, question)
            a = run_ai("Searching the filing for the answer...", go)
            if a:
                history = store.setdefault((fkey, "qa"), [])
                history.insert(0, a)
        for a in store.get((fkey, "qa"), []):
            st.markdown(f"**{a.title}**")
            show_analysis(a)
            st.divider()

    if owner and llm_available():
        show_spending()


def show_spending() -> None:
    """'$X of $5 used' bar, read after this run's AI requests so it is up to date."""
    spend = SpendingTracker().status()
    st.divider()
    st.progress(min(spend.share, 1.0), text=f"AI spending: {spend.describe()}")
    if spend.level == "warn":
        st.warning(f"{spend.share:.0%} of your AI spending limit is used. Raise it with `fin-engine --set-budget 10` if you need more.")
    elif spend.level == "blocked":
        st.error("AI spending limit reached, so the AI buttons are paused. To allow more, run `fin-engine --set-budget 10` in the Terminal and reload the page.")
    else:
        st.caption("The limit is set with `fin-engine --set-budget`. Saved answers are free and don't count.")


# ----------------------------------------------------------------------------- owner (private)
OWNER_KEY = "owner_unlocked"
MAX_OWNER_TRIES = 5


def is_owner() -> bool:
    """True once the owner typed OWNER_PASSWORD (from .env or Streamlit Secrets) in this browser session."""
    return bool(st.session_state.get(OWNER_KEY)) and bool(config.owner_password())


def owner_sign_in() -> None:
    """Shown only when the address ends with ?owner, so visitors never see a sign-in box."""
    if is_owner() or "owner" not in st.query_params:
        return
    password = config.owner_password()
    with st.sidebar.expander("Owner sign-in", expanded=True, icon=":material/lock:"):
        if not password:
            st.caption("No owner password is set yet. In the Terminal run `fin-engine --set-owner-password` (on Streamlit Cloud: add OWNER_PASSWORD to Secrets), then reload.")
            return
        tries = st.session_state.get("owner_tries", 0)
        if tries >= MAX_OWNER_TRIES:
            st.caption("Too many wrong passwords. Close this tab and open the page again.")
            return
        with st.form("owner_form", clear_on_submit=True):
            typed = st.text_input("Password", type="password", key="owner_password")
            go = st.form_submit_button("Open owner panel")
        if go:
            if hmac.compare_digest(typed.encode(), password.encode()):
                st.session_state[OWNER_KEY] = True
                st.rerun()
            st.session_state["owner_tries"] = tries + 1
            st.error("Wrong password.")


def owner_panel() -> None:
    """Private numbers only the owner sees: AI credit used and left, today's use, SEC contact."""
    spend = SpendingTracker().status()
    with st.sidebar.expander("Owner panel", expanded=True, icon=":material/admin_panel_settings:"):
        st.metric("AI credit left (estimate)", f"${spend.left:.2f}", f"${spend.spent:.2f} of ${spend.limit:.2f} used", delta_color="off", border=True)
        st.progress(min(spend.share, 1.0))
        if spend.level == "blocked":
            st.error("Limit reached: AI analysis is paused for everyone. Raise it with `fin-engine --set-budget 10` (on Streamlit Cloud: AI_BUDGET_USD in Secrets).")
        elif spend.level == "warn":
            st.warning(f"{spend.share:.0%} of the AI credit limit is used.")
        st.caption(
            f"Today: {spend.today} paid AI analyses, ${spend.spent_today:.2f}. Visitors may use "
            f"{config.ai_daily_limit()} a day in total and {config.ai_per_visitor_limit()} each; you have no limit. "
            f"All time: {spend.requests} paid analyses."
        )
        rows = SpendingTracker().rows()[-5:]
        if rows:
            recent = pd.DataFrame(
                [{"When": str(r.get("time", "")).replace("T", " ")[:16], "What": r.get("task", ""), "Cost": f"${r['cost_usd']:.2f}"} for r in reversed(rows)]
            )
            st.dataframe(recent, hide_index=True, width="stretch")
        st.caption(
            "Counted by this app from each request's tokens. Saved answers are free. "
            "Exact balance: [Anthropic Console](https://console.anthropic.com/settings/billing)."
        )
        st.caption(f"SEC contact in use: {sec_edgar.SEC_USER_AGENT or 'not set'}")
        if st.button("Lock owner panel", icon=":material/lock:", key="owner_lock"):
            st.session_state.pop(OWNER_KEY, None)
            st.rerun()


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.html('<div class="fe-brand"><div><b>Forecast Engine</b><p class="fe-eyebrow">SEC · Markets · Models</p></div></div>')
    st.html('<p class="fe-eyebrow" style="margin-top: 0.4rem">Run a forecast</p>')
    with st.form("inputs"):
        ticker = st.text_input("Ticker", value="AAPL", help="US-listed company that files with the SEC, e.g. AAPL, MSFT, NVDA").strip().upper()
        target = st.selectbox("What to forecast", TARGETS, format_func=TARGET_LABELS.get)
        horizon_label = st.radio(
            "Forecast horizon",
            list(HORIZONS),
            help="Next quarter: one quarter ahead (most accurate). Next year: every quarter to the end of the company's next fiscal year, with full-year totals you can compare with analysts' annual estimates.",
        )
        test_size = st.slider("Test quarters (held out)", min_value=4, max_value=12, value=8, help="The last N quarters are hidden from the models and used to score them.")
        source_label = st.radio("Data", ["Live (SEC + Yahoo)", "Demo (synthetic, offline)"], help="Demo runs without internet on generated numbers.")
        with st.expander("Advanced"):
            refit = st.checkbox("Refit before every test quarter (walk-forward)", value=True)
            # The SEC contact is private: visitors never see it; only the owner can change it here.
            user_agent, remember = sec_edgar.SEC_USER_AGENT, False
            if is_owner():
                user_agent = st.text_input(
                    "SEC contact (name + email)",
                    value=sec_edgar.SEC_USER_AGENT,
                    help="The SEC asks automated tools to identify themselves and refuses requests without a name and email. Filled from SEC_USER_AGENT in .env or Streamlit Secrets.",
                )
                remember = st.checkbox("Remember this contact on this computer (saved in .env)", value=False)
        submitted = st.form_submit_button("Run forecast", type="primary", width="stretch", icon=":material/play_arrow:")
    refresh_clicked = st.button(
        "Refresh data",
        icon=":material/refresh:",
        width="stretch",
        help="Data is saved after the first download (filings for 24 h, prices for 6 h). Press this to download the latest SEC filings and prices now.",
    )
    st.caption("Errors are measured out-of-sample: every model is refit only on quarters before the one it predicts.")
owner_sign_in()
if is_owner():
    owner_panel()

source = "sample" if source_label.startswith("Demo") else "live"

if submitted and remember and is_owner() and "@" in user_agent:
    save_sec_contact(user_agent)
if submitted:
    st.session_state["params"] = (ticker or "DEMO", target, test_size, source, refit, user_agent.strip(), HORIZONS[horizon_label])

st.html(
    '<div class="fe-hero"><p class="fe-eyebrow">Financial Forecasting Engine</p>'
    "<p>Ticker in, validated forecasts out: SEC filings and market data, seven forecasting models plus an ensemble, "
    "a strict walk-forward backtest, and an Excel report.</p></div>"
)

params = st.session_state.get("params")
if not params:
    st.info("Pick a ticker and a metric in the sidebar, then press **Run**. No internet? Choose **Demo** data.")
    st.stop()

p_ticker, p_target, p_test, p_source, p_refit, p_ua, p_horizon = params
if p_source == "live" and "@" not in p_ua:
    if is_owner():
        st.warning("The SEC needs your name and email before it sends filings. Add them under **Advanced > SEC contact** and tick **Remember**, then press **Run**.")
    else:
        st.warning("Live data isn't available right now. Choose **Demo** data in the sidebar to try the app.")
    st.stop()

force_refresh = refresh_clicked and p_source == "live"
if force_refresh:
    # Drop the in-memory copies; the disk cache is bypassed by _refresh=True below.
    load_inputs.clear()
    load_revenue_extras.clear()
    run_engine.clear()
    excel_bytes.clear()

with st.spinner(f"Fetching data and backtesting models for {p_ticker}..."):
    try:
        result = run_engine(p_ticker, p_target, p_test, p_source, p_refit, p_ua, p_horizon, _refresh=force_refresh)
    except DataAccessError as e:  # known problem with a clear fix: no stack trace needed
        st.error(f"Could not run {p_ticker}: {e}")
        st.stop()
    except Exception as e:  # show a readable message instead of a stack trace
        st.error(f"Could not run {p_ticker}: {e}")
        with st.expander("Details"):
            st.exception(e)
        st.stop()

shown_ticker = "DEMO" if p_source == "sample" else p_ticker
for note in result.notes:
    st.warning(note)
if force_refresh:
    st.success(f"Downloaded fresh data for {p_ticker}.")

# ----------------------------------------------------------------------------- headline numbers
metrics = result.metrics.reset_index() if "model" not in result.metrics.columns else result.metrics.copy()
best = metrics.iloc[0]
nq = result.next_quarter
st.html(f'<div class="fe-hero"><h2>{html.escape(shown_ticker)} <span>/ {TARGET_LABELS[p_target]}</span></h2></div>')
if result.data_sources:
    st.caption(" · ".join(result.data_sources))

with st.container(border=True):
    share_price_panel(p_ticker, p_source)

def vs_consensus(kind_key: str) -> str | None:
    """'+2.4% vs Wall Street' for the comparison row of this period, if there is a consensus."""
    comp = result.comparison
    if comp.empty:
        return None
    row = comp[comp["period"] == kind_key]
    if row.empty or pd.isna(row["gap_vs_consensus_%"].iloc[0]):
        return None
    return f"{row['gap_vs_consensus_%'].iloc[0]:+.1f}% vs Wall Street"


c1, c2, c3, c4 = st.container(key="headline").columns(4)
years = result.fiscal_years
if p_horizon == "year" and not years.empty and p_target not in RATIO_TARGETS:
    nxt_year = years.iloc[-1]
    c1.metric(
        f"{nxt_year['label']} forecast (full year)",
        fmt_value(nxt_year["total"], p_target),
        delta=vs_consensus(f"{nxt_year['label']} full year"),
        delta_color="off",
        border=True,
        help=f"Sum of the four quarters of fiscal {nxt_year['fiscal_year']}. The table below shows each quarter.",
    )
elif nq:
    c1.metric(
        f"Next quarter: {nq.get('fiscal_label', nq['period_end'])}",
        fmt_value(nq["forecast"], p_target),
        delta=vs_consensus(nq.get("fiscal_label", "")),
        delta_color="off",
        border=True,
        help=f"The quarter ending about {nq['period_end']}, named the way the company names it.",
    )
c2.metric("Best model", SHORT_LABELS.get(best["model"], best["model"]), help=MODEL_LABELS.get(best["model"]), border=True)
c3.metric("Test MAE", fmt_value(best["MAE"], p_target), border=True)
vs_naive = best.get("RMSE_vs_naive")
c4.metric(
    "Test RMSE",
    fmt_value(best["RMSE"], p_target),
    delta=None if pd.isna(vs_naive) or best["model"] == "naive" else f"{(vs_naive - 1):+.0%} vs naive",
    delta_color="inverse",
    border=True,
)

if p_horizon == "year":
    with st.container(border=True):
        year_section(result)
with st.container(border=True):
    comparison_section(result, p_source)

# ----------------------------------------------------------------------------- tabs
tab_chart, tab_models, tab_news, tab_filing, tab_data = st.tabs(["Actual vs forecast", "Model ranking", "News", "Filing analysis (AI)", "Data"])

with tab_chart:
    all_models = list(metrics["model"])
    chosen = st.multiselect(
        "Models to show",
        all_models,
        default=all_models[:1],
        format_func=lambda m: MODEL_LABELS.get(m, m),
    )
    st.altair_chart(chart(result, chosen), width="stretch")
    train_q = len(result.features) - p_test
    ahead_text = (
        "The diamonds are the forecasts to the end of next fiscal year."
        if p_horizon == "year"
        else "The diamond is the forecast for the quarter after the latest filing, made by the best model."
    )
    st.caption(f"{train_q} quarters for training, last {p_test} for testing. The shaded area is the test window. {ahead_text}")

with tab_models:
    table = pd.DataFrame(
        {
            "Rank": metrics["rank"].astype(int),
            "Model": metrics["model"].map(lambda m: MODEL_LABELS.get(m, m)),
            "MAE": metrics["MAE"].map(lambda v: fmt_value(v, p_target)),
            "RMSE": metrics["RMSE"].map(lambda v: fmt_value(v, p_target)),
            "MAPE": metrics["MAPE_%"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}%"),
        }
    )
    if "RMSE_vs_naive" in metrics:
        table["RMSE vs naive"] = metrics["RMSE_vs_naive"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Lower is better. RMSE vs naive below 1.00 means the model beats simply repeating last quarter.")
    if result.ensemble_members:
        names = ", ".join(SHORT_LABELS.get(m, m) for m in result.ensemble_members)
        st.caption(
            "The ensemble averages the 3 models with the lowest past error, re-chosen before every test quarter "
            f"using only earlier quarters. It currently averages: {names}."
        )

    st.markdown("**Every test-window prediction**")
    preds = result.predictions.copy()
    preds["Quarter end"] = preds["period_end"].dt.date
    preds["Model"] = preds["model"].map(lambda m: MODEL_LABELS.get(m, m))
    for col, name in [("actual", "Actual"), ("predicted", "Predicted"), ("error", "Error")]:
        preds[name] = preds[col].map(lambda v: fmt_value(v, p_target))
    st.dataframe(preds[["Quarter end", "Model", "Actual", "Predicted", "Error"]], hide_index=True, width="stretch")

with tab_news:
    news_tab(p_ticker, p_source, p_ua)

with tab_filing:
    filing_tab(result, p_ticker, p_source, p_ua, params)

with tab_data:
    st.markdown("**Quarterly panel** (what the models are built from)")
    st.dataframe(result.panel, width="stretch")
    if not result.guidance.empty:
        st.markdown("**Management revenue guidance** (from the earnings press releases filed with the SEC)")
        g = result.guidance
        st.dataframe(
            pd.DataFrame(
                {
                    "Quarter": g["period_end"].map(result.fiscal.long_label),
                    "Low": g["low"].map(lambda v: fmt_value(v, "revenue")),
                    "High": g["high"].map(lambda v: fmt_value(v, "revenue")),
                    "Release filed": g["filed"],
                    "What it says": g["sentence"],
                    "Press release": g["url"],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={"Press release": st.column_config.LinkColumn(display_text="open")},
        )
    st.markdown("**Source records** (each value with its filing)")
    st.dataframe(result.raw_fundamentals, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- download
st.divider()
summary = st.session_state.get("ai_results", {}).get(((p_ticker, st.session_state.get("filing_choice", next(iter(FILING_CHOICES)))), "summary", params))
if summary:
    result = replace(result, llm_summary=summary.plain_text())
key = params + (result.llm_summary,)
st.download_button(
    "Download Excel report (Dashboard + Raw Data)",
    icon=":material/download:",
    data=excel_bytes(result, key),
    file_name=f"{shown_ticker}_{p_target}_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    type="primary",
)
