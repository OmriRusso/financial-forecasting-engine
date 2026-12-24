# Financial Forecasting Engine

Ticker in, validated forecasts out. The engine pulls a company's quarterly fundamentals
from SEC EDGAR and its prices from Yahoo Finance, builds leakage-safe features, runs a
suite of forecasting models through a strict walk-forward backtest, and scores every
model out-of-sample with **MAE** and **RMSE**.

![Overview of the web app with demo data](docs/screenshot-overview.png)

*Screenshots use the built-in demo data, which is synthetic.*

## What it does

- **Forecasts** revenue, net income, cash flow and margins for the next quarter or through the
  end of the next fiscal year, for US-listed companies that file 10-Qs and 10-Ks in USD.
- **Compares models fairly**: 7 models plus an ensemble compete on quarters they never saw, and
  two more models use management's revenue guidance when the company publishes it.
- **Reads the filing with AI** (Claude): summary, what changed, peer comparison and Q&A, with
  the exact quotes behind each answer.
- **Shows context**: share price, latest news, and our forecast next to Wall Street's estimates.
- **Exports to Excel**: a two-tab report whose error metrics are live formulas
  ([sample report](examples/sample_report_DEMO_revenue.xlsx), synthetic data).

## Example result: Apple revenue

One live run on 16 December 2026, tested on the last 8 reported quarters:

| Model | MAE | RMSE | MAPE | RMSE vs naive |
|---|---|---|---|---|
| SARIMA (best) | $2.9B | $4.8B | 2.4% | 0.20 |
| Top-3 ensemble | $5.4B | $7.1B | 4.6% | 0.30 |
| Ridge on lags | $5.4B | $7.3B | 4.6% | 0.30 |
| Naive (same as last quarter) | $18.6B | $23.9B | 16.0% | 1.00 |

Eight quarters is a small sample, and the best model is picked on that same window, so read
these errors as indicative. Results differ by company and change as new filings arrive.

## How it fits together

```mermaid
flowchart LR
    T([Ticker]) --> SEC[SEC EDGAR<br/>10-Q, 10-K, 8-K]
    T --> YF[Yahoo Finance<br/>prices, estimates]
    SEC --> C[(Disk cache)]
    YF --> C
    C --> F[Clean quarters<br/>and features]
    F --> B[Walk-forward backtest<br/>MAE, RMSE]
    M[7 models, ensemble,<br/>guidance models] --> B
    B --> R[Forecast]
    C --> AI[Claude filing analysis<br/>with citations]
    R --> UI[Streamlit web app]
    R --> X[Excel report]
    AI --> UI
    AI --> X
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Offline demo on SYNTHETIC data (no network needed)
fin-engine DEMO --source sample

# Real data. The SEC requires a contact (name + email) on automated requests.
# Save it once; it goes to .env (ignored by git). SEC_USER_AGENT in the environment also works.
fin-engine --set-contact "Your Name your.email@example.com"
fin-engine AAPL --target revenue --test-size 8
fin-engine MSFT --target operating_margin
fin-engine NVDA --horizon year          # every quarter to the end of next fiscal year + full-year totals
fin-engine NVDA --show-guidance         # check which revenue guidance was read from the earnings releases

pytest          # 143 tests, all offline (SEC, Yahoo and Claude are faked)
```

## Web UI

![Actual vs forecast chart with demo data](docs/screenshot-dark-chart.png)

```bash
streamlit run app.py
```

Opens at http://localhost:8501. Type a ticker, pick a metric and press **Run**. The page
shows the company's share price (live from Yahoo Finance during trading hours, with the
day's change, 52-week range and a 1M–1Y price chart; it refreshes itself every minute),
the next-quarter forecast, a **News** tab with the latest article about the company from
Yahoo Finance, WSJ and Barron's (headline, date, link and the publisher's own one-line
summary; no AI or API key needed), the best model with its test MAE and RMSE, an
actual-vs-forecast chart over the test window, the full model ranking, the source data,
and a button that downloads the two-tab Excel report. Choose **Demo** data to run offline.
Results are cached per input, so re-running the same ticker is instant. Press
**Refresh data** in the sidebar to download the latest filings and prices now.

## Public visitors and the owner panel

The web app is built to be shared. Visitors see the forecasts, news and AI analysis, and
nothing about the owner's settings:

- **Private settings stay private.** The SEC contact, the API key and the owner password are
  read from `.env` on your own computer, or from the app's **Secrets** on Streamlit Community
  Cloud (see `.streamlit/secrets.toml.example`). The SEC contact field is shown to the owner only.
- **The AI credit is protected.** Each visitor gets a few paid AI analyses
  (`AI_PER_VISITOR_LIMIT`, default 2) and the whole site gets a daily number
  (`AI_DAILY_LIMIT`, default 5), on top of the total limit (`AI_BUDGET_USD`, default $5).
  Saved answers are free and always shown. Visitors never see costs or limits, only
  "Please come back tomorrow" when the day's analyses are used.
- **Owner panel.** Set a password once with `fin-engine --set-owner-password` (or
  `OWNER_PASSWORD` in Secrets), open the app with `?owner` at the end of the address
  (e.g. `http://localhost:8501/?owner`), and type it. The sidebar then shows the AI credit
  left (an estimate from the app's own log), today's use, the last requests and the SEC contact,
  and the cost notes come back next to the AI buttons. The owner is never limited. For the exact
  balance, check the Anthropic Console; on Streamlit Cloud the app's log starts again when
  the app restarts, so also set a spend limit in the Console as the hard backstop.

## Forecast vs Wall Street

Sites such as TipRanks and Yahoo Finance show analysts' estimates. To make our numbers
directly comparable, the app does three things for revenue:

* **Fiscal quarter names.** Quarters are labelled the way the company names them, e.g.
  Apple's Oct–Dec 2026 quarter is *FY Q1 2027* and Nvidia's Nov 2026–Jan 2027 quarter is
  *FY Q4 2027*. The fiscal year end is read from the quarters that came from 10-Ks
  (`fiscal.py`).
* **Next quarter or next year.** The sidebar's *Forecast horizon* switch (CLI `--horizon year`)
  forecasts every quarter to the end of the next fiscal year and adds full-year totals
  (reported quarters of the current year + forecast quarters). Each forecast feeds the
  next one. The model for this view is chosen by a separate backtest of **4-quarter
  totals**, because the best one-quarter model is not always the best a year out (a model
  that follows recent growth compounds it).
* **Consensus side by side.** Our forecast next to the average analyst estimate (Yahoo
  Finance, `data/consensus.py`), its low-high range and number of analysts, and the
  company's own guidance, with the gap in %.

**Management guidance as a model.** Analysts start from what management guides
("Revenue is expected to be $130.0 billion, plus or minus 3%"). `data/guidance.py` reads
that sentence from each quarterly earnings press release (8-K Item 2.02, exhibit 99.1)
and two models use it: `guidance_midpoint` and `guidance_adjusted` (midpoint × the
company's median actual/guide ratio over its last 8 guided quarters, i.e. its typical
beat). They are backtested like every other model. Guidance for quarter *t* is published
with the results of *t − 1*, so using it is fair for a one-step forecast; in multi-quarter
paths it is used for the first quarter only. Some companies (Apple, Microsoft) give
guidance only on the earnings call, so these models are left out for them.

## AI filing analysis (Claude)

The numbers say *what* the forecast is; the filing says *why*. The **Filing analysis (AI)**
tab in the web UI (and `--analyze` / `--ask` on the command line) reads the company's
latest 10-Q or 10-K and gives:

* **Executive summary**: results, top risks and management's outlook, related to the
  engine's own forecast. It also fills the Excel Dashboard's summary box.
* **What changed**: material changes versus the previous filing of the same type (new or
  removed risks, shifts in margins or revenue drivers, changed guidance).
* **Peer comparison**: a table of last-12-months revenue, growth and margins for the
  company and 2–3 peers, computed by the engine from each company's SEC data (no AI
  needed), plus an optional AI commentary on it.
* **Ask the filing**: questions such as "What did Apple say about China?"

How it stays trustworthy and cheap:

* `data/filings.py` downloads the filing's HTML from EDGAR, converts it to text and cuts
  out Business (10-K), Risk Factors and MD&A. Headings also appear in the table of
  contents, so for each heading the longest run of text up to the next "Item" is kept.
* Each section goes to Claude as a document with **citations** turned on, so every
  statement comes back with the exact sentences it relies on, shown as numbered quotes.
  The totals a filing reports (revenue, profit, EPS, cash flow) often sit outside those
  sections, so the summary also gets them from the SEC's structured data for that same
  filing (`data/reported.py`), as one more document it can quote.
  The engine's numbers are passed as labelled context, never mixed up with company guidance.
* Answers are saved in `.cache/llm/` (30 days): the same question on the same filing is
  free the second time. The filing is marked for prompt caching, so follow-up questions
  within a few minutes reuse it at a tenth of the input price.
* Model: `claude-opus-5-5` (change with `FIN_ENGINE_LLM_MODEL`), with the server-side
  refusal fallback enabled. Each answer shows its approximate cost: roughly $0.05–0.25
  for a 10-Q and $0.15–0.50 for a 10-K, depending on its length.

```bash
fin-engine --set-api-key                     # paste your key once (stored in .env, hidden while typing)
fin-engine --set-budget 5                    # AI spending limit in USD (default 5)
fin-engine --spending                        # what the AI has cost so far
fin-engine AAPL --show-filing                # check the sections found (no key needed)
fin-engine AAPL --analyze                    # summary in the terminal and in the Excel report
fin-engine AAPL --ask "What did Apple say about China?"
```

**Spending limit.** Every paid AI request is logged in `ai_spending.csv` (ignored by git)
with its tokens and cost. The app shows "$X of $5.00 used", warns at 80%, and blocks any
request that could pass the limit, before it is sent. Saved answers are free and not
counted. `fin-engine --spending` shows the total; `fin-engine --set-budget 10` changes the
limit (stored in `.env`). The Anthropic Console's own spend limit is the hard backstop.

No AI call ever runs on its own: each AI part runs only when its button is pressed (or with `--analyze` / `--ask`), and the expected cost is shown next to each button. Without a key everything else works and the AI buttons explain how to add one.

## Caching

Downloads are saved under `.cache/` (change with `FIN_ENGINE_CACHE`) and reused until
they expire, so repeat runs are fast and stay well under the SEC's rate limit:

| Data | File | Kept for |
|---|---|---|
| SEC ticker → CIK list | `.cache/sec/company_tickers.json` | 7 days |
| SEC XBRL company facts | `.cache/sec/companyfacts_CIK##########.json` | 24 hours |
| Daily share prices | `.cache/prices/<TICKER>_<start>.csv` | 6 hours |
| SEC list of a company's filings | `.cache/sec/submissions_CIK##########.json` | 24 hours |
| Filing text (10-K / 10-Q) | `.cache/sec/<TICKER>_<accession>.txt` | 1 year (filings never change) |
| AI answers | `.cache/llm/<task>_<hash>.json` | 30 days |

- Expired data is downloaded again automatically. If that download fails (SEC or Yahoo
  down), the last saved copy is used and the run says so.
- Every run reports where its data came from, e.g. `DATA: SEC filings: from cache
  (downloaded 2.0 h ago)`.
- `fin-engine AAPL --refresh` downloads fresh data; `--clear-cache` deletes all saved files.
- The web UI adds two in-memory layers: each ticker's data (so switching metric is
  instant) and each finished result. Expiry times live in `config.CACHE_TTL_HOURS`.

Every run also writes `outputs/<TICKER>/<target>/<TICKER>_<target>_report.xlsx`
(skip with `--no-excel`).

Targets: `revenue`, `net_income`, `operating_income`, `operating_cash_flow`,
`free_cash_flow`, `operating_margin`, `net_margin`, `fcf_margin`.

## Architecture

```
ticker
  │
  ├─► data/sec_edgar.py   ticker → CIK → XBRL companyfacts → clean quarterly facts
  ├─► data/market.py      daily prices (yfinance) → quarter-end return & volatility
  ├─► data/news.py        latest Yahoo / WSJ / Barron's article (public feeds, publisher teasers)
  ├─► data/filings.py     latest 10-Q/10-K → text → Business, Risk Factors, MD&A
  ├─► data/reported.py    revenue, profit, EPS, cash flow the filing reports (SEC XBRL)
  ├─► data/guidance.py    earnings releases (8-K ex. 99.1) → management's revenue guidance
  ├─► data/consensus.py   Wall Street consensus revenue estimates (Yahoo Finance)
  │        (data/sample.py: offline synthetic source; data/cache.py: disk cache with expiry)
  ▼
features/normalize.py     long audit table → wide quarterly panel + margins, FCF
features/engineering.py   lags, rolling mean/std, YoY growth, quarter dummies (t-1 only)
  ▼
evaluation/split.py       chronological train/test split (last N quarters = test)
evaluation/backtest.py    walk-forward: refit on data < t, predict t, repeat
models/                   naive, seasonal naive, moving average, Holt, Holt-Winters,
                          SARIMA, ridge on lags, guidance (midpoint / x typical beat), top-3 ensemble
fiscal.py                 fiscal calendar: "FY Q1 2027 (Oct–Dec 2026)" names
evaluation/metrics.py     MAE, RMSE, MAPE, RMSE relative to naive
  ▼
pipeline.py → EngineResult (raw data, panel, features, predictions, metrics, next-quarter forecast)
            → outputs/<TICKER>/<target>/*.csv + summary.json
analysis/llm.py           Claude: summary, material changes, peer commentary, Q&A (cited quotes)
analysis/spending.py      AI cost log + spending limit (warn at 80%, block at limit)
analysis/peers.py         peer table (TTM revenue, growth, margins) from SEC data
report/excel.py           two-tab workbook: Dashboard (with AI summary) + Raw Data
app.py                    Streamlit UI over pipeline.run() + export_workbook()
```

## Excel report

* **Dashboard**: key results (best model, test MAE/RMSE, next-quarter forecast), a
  ranked model comparison, every test-window prediction, a history-vs-forecast chart, and
  the AI executive summary of the latest filing (when one was made). MAE, RMSE, MAPE and rank are **live Excel
  formulas** over the prediction table, so a reviewer can recheck the error numbers in Excel itself.
* **Raw Data**: every source record behind the numbers: metric, quarter, value, whether
  it was derived, form type, filing date, accession number, XBRL tag and a link to the
  filing on EDGAR. Market data used as model inputs sits alongside.

## Design decisions worth knowing

**Turning filings into clean quarters.** XBRL facts are not tidy quarters: cash-flow
items in 10-Qs are year-to-date, Q4 only exists inside the 10-K annual figure, and the
same period is restated in later filings. `quarterize_facts` keeps the latest filing per
period and derives missing quarters by differencing cumulative facts that share a start
date (e.g. Q4 = FY − 9M YTD). Derived values are flagged `derived=True`, and every value
keeps its source form, accession number and XBRL tag for auditability.

**Tag drift.** Companies change tags (e.g. `Revenues` → ASC 606's
`RevenueFromContractWithCustomerExcludingAssessedTax`). Each metric has a priority list of
tags and each quarter is taken from the best tag that reports it.

**No leakage, enforced by tests.**
* Every feature for quarter *t* is built from data shifted by ≥ 1 quarter; market data is
  aligned with a backward as-of join, so a quarter never sees later prices.
* The test window is the last N quarters; models are refit only on data strictly before
  each test quarter. Hyper-parameters (Holt's α/β, ridge penalty, SARIMA orders,
  Holt-Winters seasonality type, ensemble members) are chosen inside that
  training window only.
* `tests/test_features.py` shocks one quarter and asserts no earlier feature changes;
  `tests/test_evaluation.py` uses a spy model to assert it never sees the quarter it predicts.

**Baselines first.** A model is only interesting if it beats naive forecasts, so the
metrics table includes `RMSE_vs_naive` (below 1 = better than "same as last quarter").

**The models.**

| Model | What it learns | Why it is in the suite |
|---|---|---|
| `naive`, `seasonal_naive_4`, `moving_avg_4` | last quarter / same quarter last year / last-year average | benchmarks every other model must beat |
| `holt_linear` | level + trend, recent quarters weigh most | simple trend follower |
| `holt_winters` | level + damped trend + quarterly seasonality (additive or multiplicative, picked by AIC) | handles seasonal businesses such as a strong holiday quarter |
| `sarima` | seasonal ARIMA (p,1,q)(P,1,Q)[4]; orders picked by AIC on the first training window, coefficients refit each step | the textbook statistical time-series model |
| `ridge_lags` | ridge regression on lag, rolling, growth and market features | uses information beyond the series itself |
| `ensemble_top3` | equal-weight average of the 3 base models with the lowest past one-step RMSE | errors of different models partly cancel |

The ensemble chooses its members without seeing the future: the base models also
forecast a 4-quarter validation window just before the test window (never scored), and
before each test quarter the 3 models with the lowest RMSE on all earlier one-step
forecasts are averaged. SARIMA and Holt-Winters fall back to the seasonal naive forecast,
with a note in the results, if statsmodels cannot fit a window.

## Known limitations (assumptions to revisit)

* Quarterly history from XBRL starts around 2009–2011, so a series has ~50–60 points. That
  is short; results on 8 test quarters are indicative, not statistically conclusive.
* The next-year view feeds forecasts back in quarter by quarter, so its error grows with
  distance; the 4-quarter backtest error is shown next to it.
* Yahoo's "current quarter" estimate moves on as soon as a company reports. In the few
  days between an earnings release and its 10-Q/10-K, the consensus may already refer to
  the quarter after the one we forecast.
* Guidance is read with patterns that cover the usual wordings ("expected to be $X
  billion, plus or minus Y%", "between $X and $Y billion"); a release worded differently
  is skipped. `fin-engine TICKER --show-guidance` shows what was read.
* Values are taken as last reported. When a company later restates a year (e.g. a new
  accounting standard), that restated figure replaces the original, and a derived Q4 can
  absorb the whole year's restatement. Across AAPL, MSFT and NVDA this touches a handful
  of pre-2020 quarters and none of the recent test windows.
* Some companies tag a metric in their 10-Qs but not in their 10-K (NVDA's capital
  spending before 2023 is an example), so Q4 cannot be derived. The engine then uses
  only the unbroken recent run of quarters and says so if that is too short to test.
* Segment-level revenue and non-USD filers are out of scope.
* The section finder relies on standard "Item 1A. Risk Factors" style headings. Filings
  with unusual layouts may miss a section; `--show-filing` shows what was found, and the
  analysis then works from the sections that were found.
* AI answers can still be wrong; the quotes are there so they can be checked.
* yfinance is an unofficial Yahoo wrapper and can break; prices are only used as
  secondary features, so the core forecast still works off SEC data.

## Disclaimer

A student portfolio project for learning purposes. Not investment advice.
